package llm

import "random"
import { Ordering } from "cmp"

/// Repeats are looked for in this many of the latest tokens.
const repeatWindow: uint = 64

/// Picks the next token from its scores.
public struct Sampler {
    opts: SampleOptions
    rng: random.Seeded
}

/// How to pick a token. Each rule works on what the one before it left.
@derive(Clone, Copy, Debug)
public struct SampleOptions {
    /// 0 always picks the best token. Higher is more varied.
    public temperature: float32
    /// Only the best `topK` tokens. 0 for no limit.
    public topK: uint
    /// Only the best tokens that together have this probability. 1 for no limit.
    public topP: float32
    /// Only tokens at least this likely, compared to the best. 0 for no limit.
    public minP: float32
    /// Above 1, makes recently used tokens less likely.
    public repeatPenalty: float32
}

implement Sampler {
    public func new(opts: SampleOptions, seed: uint64) -> Sampler {
        Sampler { opts, rng: random.Seeded.new(seed) }
    }

    /// True when sampling is pure argmax with no repeat penalty.
    internal func isGreedy(&self) -> bool {
        self.opts.temperature <= 0.0 && self.opts.repeatPenalty == 1.0
    }

    /// The next token. `scores` has one for each token in the vocabulary, and
    /// `recent` is the tokens so far.
    public func pick(&mut self, scores: &mut [float32], recent: &[uint32]) -> uint32 {
        let o = self.opts
        if o.repeatPenalty != 1.0 {
            let recent = &recent[recent.len().saturatingSub(repeatWindow)..]
            for (i, &id) in recent.iter().enumerate() {
                if !recent[..i].contains(&id) && (id as uint) < scores.len() {
                    let s = &mut scores[id as uint]
                    *s = if *s > 0.0 { *s / o.repeatPenalty } else { *s * o.repeatPenalty }
                }
            }
        }
        if o.temperature <= 0.0 || o.topK == 1 {
            return best(scores)
        }

        var left: Vec<(uint32, float32)> = Vec.withCapacity(scores.len())
        for (i, &s) in scores.iter().enumerate() {
            left.push((i as uint32, s / o.temperature))
        }
        if o.topK > 0 && o.topK < left.len() {
            let _ = left.selectNthUnstableBy(o.topK - 1, bestFirst)
            left.truncate(o.topK)
        }
        left.sortUnstableBy(bestFirst)

        // Scores to probabilities.
        let top = left[0].1
        var total: float32 = 0.0
        for t in &mut left {
            t.1 = (t.1 - top).exp()
            total += t.1
        }
        var sum: float32 = 0.0
        var keep: uint = 0
        for t in &left {
            // The best token is always kept, and its value is 1 here.
            if keep > 0 && (sum >= o.topP * total || t.1 < o.minP) {
                break
            }
            sum += t.1
            keep += 1
        }
        var at = self.rng.float() as float32 * sum
        for t in &left[..keep] {
            at -= t.1
            if at < 0.0 {
                return t.0
            }
        }
        left[keep - 1].0
    }
}

/// By number when scores are equal, so that a seed always gives the same tokens.
func bestFirst(a: &(uint32, float32), b: &(uint32, float32)) -> Ordering {
    b.1.totalCmp(&a.1).then(a.0.cmp(&b.0))
}

func best(scores: &[float32]) -> uint32 {
    var top: uint = 0
    for i in 1..scores.len() {
        if scores[i] > scores[top] {
            top = i
        }
    }
    top as uint32
}
