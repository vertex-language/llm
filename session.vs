package llm

import { CacheOptions, KvCache } from "nn"
import "tensor"

/// Tokens read in one step. A long prompt goes in pieces, so that no single
/// GPU launch runs for long enough to be stopped.
const prefillStep: uint = 256

/// One context: the tokens a model has read, and what it remembers of them.
///
/// ```vertex
/// var s = model.newSession()?
/// let scores = s.feedBlocking(&model.tokenizer().encodeIds("The capital of France is")?)?
/// ```
public struct Session<a> {
    model: &a Model
    cache: KvCache
    ids: Vec<uint32>
}

implement<a> Session<a> {
    internal func new(model: &a Model) -> Result<Session<a>> {
        let d = model.lm.dims()
        let opts = CacheOptions.new(d.layers, d.kvHeads, d.headDim, model.contextLen).withEncoding(model.cacheEncoding)
        Ok(Session { model, cache: KvCache.new(&opts, &model.device)?, ids: Vec.new() })
    }

    public func model(&self) -> &a Model {
        self.model
    }

    /// Every token read so far.
    public func ids(&self) -> &[uint32] {
        &self.ids[..]
    }

    /// How many more tokens fit.
    public func remaining(&self) -> uint {
        self.model.contextLen - self.ids.len()
    }

    /// Reads `ids`, and returns a score for each token in the vocabulary: how
    /// likely it is to come next. Reads nothing if there's no room.
    public func feedBlocking(&mut self, ids: &[uint32]) -> Result<Vec<float32>> {
        self.read(ids, false)
    }

    /// Like `feedBlocking`, but with the scores after every one of `ids`, one
    /// after another: `ids.len()` times the vocabulary.
    public func feedAllBlocking(&mut self, ids: &[uint32]) -> Result<Vec<float32>> {
        self.read(ids, true)
    }

    func read(&mut self, ids: &[uint32], every: bool) -> Result<Vec<float32>> {
        let vocabulary = self.model.lm.dims().vocabulary
        if ids.isEmpty() {
            panic("llm: a session needs at least one token to read")
        }
        if let Some(id) = ids.iter().find(func(id) { **id as uint >= vocabulary }) {
            panic("llm: token {} isn't in a vocabulary of {}", id, vocabulary)
        }
        if ids.len() > self.remaining() {
            return Err(Error.ContextFull { needed: self.ids.len() + ids.len(), max: self.model.contextLen })
        }
        self.cache.reserve(ids.len())?
        var out: Vec<float32> = Vec.new()
        var at: uint = 0
        while at < ids.len() {
            let end = (at + prefillStep).min(ids.len())
            let hidden = self.model.lm.forward(&ids[at..end], &mut self.cache)
            self.ids.extendFromSlice(&ids[at..end])
            if every {
                out.extendFromSlice(&self.model.lm.scores(&hidden).toVecBlocking()?[..])
            } else if end == ids.len() {
                let last = tensor.on(&self.model.device).fromSlice(&[(end - at - 1) as uint32], &[1])
                out = self.model.lm.scores(&hidden.take(&last)).toVecBlocking()?
            }
            at = end
        }
        Ok(out)
    }

    /// Goes back to the first `n` tokens.
    public func truncate(&mut self, n: uint) {
        if n < self.ids.len() {
            self.cache.truncate(n)
            self.ids.truncate(n)
        }
    }

    /// Reads `ids` from the start, reusing the tokens already read that match,
    /// and returns the scores after the last one, and how many were reused.
    public func replaceBlocking(&mut self, ids: &[uint32]) -> Result<(Vec<float32>, uint)> {
        if ids.len() > self.model.contextLen {
            return Err(Error.ContextFull { needed: ids.len(), max: self.model.contextLen })
        }
        var same: uint = 0
        // The last token is always read, for its scores.
        while same < self.ids.len() && same + 1 < ids.len() && self.ids[same] == ids[same] {
            same += 1
        }
        self.truncate(same)
        Ok((self.feedBlocking(&ids[same..])?, same))
    }
}
