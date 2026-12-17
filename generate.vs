package llm

import "random"
import { VecDeque } from "collections"
import { Instant } from "time"
import { DecodeStream } from "tokenizer"

/// Whether a model that can reason before it answers does.
@derive(Clone, Copy, PartialEq, Eq, Debug)
public enum ThinkingMode {
    /// Whatever the model does by default.
    Auto
    Enabled
    Disabled
}

/// How to generate a reply.
@derive(Clone, Debug)
public struct GenerateOptions {
    sample: SampleOptions
    maxTokens: Option<uint>
    stop: Vec<string>
    seed: Option<uint64>
    thinking: ThinkingMode
}

implement GenerateOptions {
    /// Temperature 0.7, the best 40 tokens, and 95% of the probability.
    public func new() -> GenerateOptions {
        GenerateOptions {
            sample: SampleOptions { temperature: 0.7, topK: 40, topP: 0.95, minP: 0.0, repeatPenalty: 1.0 },
            maxTokens: None, stop: Vec.new(), seed: None, thinking: ThinkingMode.Auto,
        }
    }

    /// 0 always picks the best token, so the reply is the same every time.
    public func withTemperature(var self, t: float32) -> GenerateOptions { self.sample.temperature = t; self }
    /// Picks among the best `k` tokens. 0 for no limit.
    public func withTopK(var self, k: uint) -> GenerateOptions { self.sample.topK = k; self }
    /// Picks among the best tokens that together have probability `p`.
    public func withTopP(var self, p: float32) -> GenerateOptions { self.sample.topP = p; self }
    /// Picks among tokens at least `p` times as likely as the best.
    public func withMinP(var self, p: float32) -> GenerateOptions { self.sample.minP = p; self }
    /// Above 1, makes recently used tokens less likely.
    public func withRepeatPenalty(var self, p: float32) -> GenerateOptions { self.sample.repeatPenalty = p; self }
    /// The most tokens to generate. Without it, up to what the context holds.
    public func withMaxTokens(var self, n: uint) -> GenerateOptions { self.maxTokens = Some(n); self }
    /// Ends the reply just before this text. Can be called more than once.
    public func withStop(var self, text: &string) -> GenerateOptions { self.stop.push(String.from(text)); self }
    /// Makes the same tokens come out every time.
    public func withSeed(var self, seed: uint64) -> GenerateOptions { self.seed = Some(seed); self }
    public func withThinking(var self, mode: ThinkingMode) -> GenerateOptions { self.thinking = mode; self }
}

/// A piece of a reply.
@derive(Clone, Debug)
public enum Event {
    Text(string)
    /// The model's reasoning, before its answer.
    Thinking(string)
    /// The reply is complete. Always the last event.
    Done(Usage, StopReason)
}

@derive(Clone, Copy, PartialEq, Eq, Debug)
public enum StopReason {
    /// The model finished.
    EndOfTurn
    MaxTokens
    StopSequence
    ContextFull
}

/// What a reply took.
@derive(Clone, Copy, Debug)
public struct Usage {
    public promptTokens: uint
    /// Prompt tokens the cache already had, from earlier in the conversation.
    public reusedTokens: uint
    public outputTokens: uint
    public prefillMs: float64
    public decodeMs: float64
}

implement Usage {
    public func tokensPerSec(&self) -> float64 {
        // The first token's scores come from reading the prompt.
        if self.outputTokens < 2 || self.decodeMs <= 0.0 { 0.0 } else { (self.outputTokens - 1) as float64 * 1000.0 / self.decodeMs }
    }
}

/// A complete reply.
@derive(Clone, Debug)
public struct Response {
    text: string
    thinking: string
    usage: Usage
    stopReason: StopReason
}

implement Response {
    public func text(&self) -> &string { self.text.asStr() }
    /// The model's reasoning. Empty if it didn't reason.
    public func thinking(&self) -> &string { self.thinking.asStr() }
    public func usage(&self) -> &Usage { &self.usage }
    public func stopReason(&self) -> StopReason { self.stopReason }
}

/// A reply as it's generated. Dropping it stops there, and what was generated
/// stays in the chat's history.
public struct ResponseStream<a, m> {
    session: &a mut Session<m>
    messages: &a mut Vec<Message>
    sampler: Sampler
    decoder: DecodeStream<m>
    splitter: Splitter
    maxTokens: Option<uint>
    scores: Vec<float32>
    /// Picked, but not read yet.
    next: Option<uint32>
    ready: VecDeque<Event>
    done: bool
    text: string
    usage: Usage
}

implement<a, m> ResponseStream<a, m> {
    internal func new(
        session: &a mut Session<m>, messages: &a mut Vec<Message>, opts: &GenerateOptions,
        scores: Vec<float32>, usage: Usage,
    ) -> ResponseStream<a, m> {
        let model = session.model()
        let splitter = Splitter.new(model.thinkIds, session.ids(), &opts.stop[..])
        ResponseStream {
            session, messages,
            sampler: Sampler.new(opts.sample, opts.seed.unwrapOrElse(func() { random.u64() })),
            decoder: model.tokenizer.decodeStream(true),
            splitter,
            maxTokens: opts.maxTokens,
            scores, next: None, ready: VecDeque.new(), done: false, text: String.new(), usage,
        }
    }

    /// The next piece, or `None` after `Done`.
    public func nextBlocking(&mut self) -> Result<Option<Event>> {
        loop {
            if let Some(ev) = self.ready.popFront() {
                if let Event.Text(t) = &ev {
                    self.text.pushStr(t.asStr())
                }
                return Ok(Some(ev))
            }
            if self.done {
                return Ok(None)
            }
            let start = Instant.now()
            let stopped = self.step()?
            self.usage.decodeMs += start.elapsed().asSecsF64() * 1000.0
            if let Some(why) = stopped {
                self.finish(why)
            }
        }
    }

    /// Collects what's left into one reply.
    public func collectBlocking(var self) -> Result<Response> {
        var r = Response { text: String.new(), thinking: String.new(), usage: self.usage, stopReason: StopReason.EndOfTurn }
        while let Some(ev) = self.nextBlocking()? {
            match ev {
                Event.Text(t) => r.text.pushStr(t.asStr())
                Event.Thinking(t) => r.thinking.pushStr(t.asStr())
                Event.Done(usage, why) => {
                    r.usage = usage
                    r.stopReason = why
                }
            }
        }
        Ok(r)
    }

    /// Generates one token.
    func step(&mut self) -> Result<Option<StopReason>> {
        if self.maxTokens.isSomeAnd(func(n) { self.usage.outputTokens >= n }) {
            return Ok(Some(StopReason.MaxTokens))
        }
        var picked: Option<uint32> = None
        if let Some(id) = self.next.take() {
            if self.session.remaining() == 0 {
                return Ok(Some(StopReason.ContextFull))
            }
            if self.sampler.isGreedy() {
                picked = Some(self.session.feedArgmaxBlocking(&[id])?)
            } else {
                self.scores = self.session.feedBlocking(&[id])?
            }
        }
        let id = match picked {
            Some(tok) => tok
            None => self.sampler.pick(&mut self.scores[..], self.session.ids())
        }
        if self.session.model().stopIds.contains(&id) {
            return Ok(Some(StopReason.EndOfTurn))
        }
        self.usage.outputTokens += 1
        self.next = Some(id)
        if self.splitter.isTag(id) {
            self.splitter.tag(id, &mut self.ready)
            return Ok(None)
        }
        if let Some(chunk) = self.decoder.step(id)? {
            if self.splitter.push(chunk.asStr(), &mut self.ready) {
                return Ok(Some(StopReason.StopSequence))
            }
        }
        Ok(None)
    }

    func finish(&mut self, why: StopReason) {
        if why != StopReason.StopSequence {
            let tail = self.decoder.flush()
            let _ = self.splitter.push(tail.asStr(), &mut self.ready)
            self.splitter.flush(&mut self.ready)
        }
        self.ready.pushBack(Event.Done(self.usage, why))
        self.done = true
    }
}

implement<a, m> Drop for ResponseStream<a, m> {
    func drop(&mut self) {
        self.messages.push(Message.assistant(self.text.asStr()))
    }
}

/// Sorts decoded text into reasoning and answer, and watches for stop texts.
struct Splitter {
    tags: Option<(uint32, uint32)>
    stop: Vec<string>
    thinking: bool
    /// Nothing but white space since the last tag, which isn't shown.
    fresh: bool
    /// Text that could be the start of a stop text.
    held: string
}

implement Splitter {
    func new(tags: Option<(uint32, uint32)>, prompt: &[uint32], stop: &[string]) -> Splitter {
        // Some templates end the prompt inside the reasoning.
        let thinking = match tags {
            Some((open, close)) => prompt.iter().rev().find(func(id) { **id == open || **id == close }) == Some(&open)
            None => false
        }
        let stop: Vec<string> = stop.iter().filter(func(s) { !s.isEmpty() }).cloned().collect()
        Splitter { tags, stop, thinking, fresh: true, held: String.new() }
    }

    func isTag(&self, id: uint32) -> bool {
        self.tags.isSomeAnd(func(t) { id == t.0 || id == t.1 })
    }

    func tag(&mut self, id: uint32, out: &mut VecDeque<Event>) {
        self.flush(out)
        self.thinking = self.tags.isSomeAnd(func(t) { id == t.0 })
        self.fresh = true
    }

    /// Adds text, and returns true if it completed a stop text.
    func push(&mut self, chunk: &string, out: &mut VecDeque<Event>) -> bool {
        let chunk = if self.fresh { chunk.trimStart() } else { chunk }
        if chunk.isEmpty() {
            return false
        }
        self.fresh = false
        if self.thinking {
            out.pushBack(Event.Thinking(String.from(chunk)))
            return false
        }
        self.held.pushStr(chunk)
        var end: Option<uint> = None
        for s in &self.stop {
            if let Some(i) = self.held.find(s.asStr()) {
                end = Some(end.unwrapOr(i).min(i))
            }
        }
        if let Some(i) = end {
            self.held.truncate(i)
            self.flush(out)
            return true
        }
        let cut = self.held.len() - self.partial()
        if cut > 0 {
            out.pushBack(Event.Text(String.from(&self.held[..cut])))
            self.held = String.from(&self.held[cut..])
        }
        false
    }

    /// How many bytes at the end of `held` could start a stop text.
    func partial(&self) -> uint {
        let held = self.held.asBytes()
        var most: uint = 0
        for s in &self.stop {
            let s = s.asBytes()
            for n in most + 1..s.len().min(held.len() + 1) {
                if held[held.len() - n..] == s[..n] {
                    most = n
                }
            }
        }
        most
    }

    func flush(&mut self, out: &mut VecDeque<Event>) {
        if !self.held.isEmpty() {
            out.pushBack(Event.Text(self.held.clone()))
            self.held.clear()
        }
    }
}
