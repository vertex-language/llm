package llm

import "gpu"
import { replace } from "mem"
import { CacheOptions, KvCache } from "nn"
import "tensor"
import { CaptureMemory, Tensor } from "tensor"

func gpuErr(r: gpu.Result<()>) -> Result<()> {
    r.mapErr(func(e) { Error.Tensor(tensor.Error.Device(e)) })
}

/// Tokens read in one step. A long prompt goes in pieces, so that no single
/// GPU launch runs for long enough to be stopped.
const prefillStep: uint = 256

/// Captured CUDA Graph for single-token decode: fixed scratch buffers +
/// 16-byte indirect `[tokenId, pos, kvLen, 0]` state tensor so one captured
/// graph replays for every decode token without recapture.
struct DecodeGraph {
    graph: gpu.Graph
    state: Tensor<uint32>
    logits: Tensor<float32>
    argmax: Tensor<uint32>
    // Holds all scratch buffers referenced by captured kernels until graph drops.
    _memory: CaptureMemory
    cacheCapacity: uint
    ropeCapacity: uint
}

enum DecodeGraphState {
    /// No capture attempted yet.
    Init
    /// Warmup completed; scratch buffers are populated and ready to capture.
    Warmup(CaptureMemory, Tensor<uint32>)
    /// Captured and ready for 1-call replay.
    Ready(DecodeGraph)
    /// Model shape or backend does not support indirect graph capture.
    Unsupported
}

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
    decodeGraph: DecodeGraphState
}

implement<a> Session<a> {
    internal func new(model: &a Model) -> Result<Session<a>> {
        let d = model.lm.dims()
        let opts = CacheOptions.new(d.layers, d.kvHeads, d.headDim, model.contextLen).withEncoding(model.cacheEncoding)
        let graphState = if model.device.backend() == gpu.Backend.Cuda {
            DecodeGraphState.Init
        } else {
            DecodeGraphState.Unsupported
        }
        Ok(Session { model, cache: KvCache.new(&opts, &model.device)?, ids: Vec.new(), decodeGraph: graphState })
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

    /// Attempts to run a single-token decode step via CUDA Graph (warmup on
    /// first decode token, capture on second, 1-call replay on all subsequent).
    /// Returns `Ok(Some((logitsVec, argmaxId)))` if handled by graph path.
    func tryDecodeGraph(&mut self, tokenId: uint32, wantLogits: bool) -> Result<Option<(Vec<float32>, uint32)>> {
        let pos = self.cache.len()
        let cacheCap = self.cache.capacity()

        // Fast path: replay an already-captured graph if capacities still match.
        if let DecodeGraphState.Ready(g) = &mut self.decodeGraph {
            if g.cacheCapacity == cacheCap && pos < g.ropeCapacity {
                gpuErr(g.state.overwrite(&[tokenId, pos as uint32, (pos + 1) as uint32, 0]))?
                gpuErr(g.graph.launch())?
                self.cache.advanceAll(1)
                self.ids.push(tokenId)
                if wantLogits {
                    return Ok(Some((g.logits.toVecBlocking()?, 0)))
                } else {
                    return Ok(Some((Vec.new(), g.argmax.itemBlocking()?)))
                }
            }
        }

        // Transition state cleanly (drop stale graph if cache/RoPE grew).
        let state = match &self.decodeGraph {
            DecodeGraphState.Unsupported => return Ok(None)
            DecodeGraphState.Init => 0
            DecodeGraphState.Warmup(_, _) => 1
            DecodeGraphState.Ready(_) => 0
        }

        if state == 0 {
            // Token 1: warmup pass into dedicated CaptureMemory pool so all scratch
            // buffers are allocated once and ready for zero-alloc graph capture.
            self.decodeGraph = DecodeGraphState.Init
            var stateBuf = tensor.on(&self.model.device).fromSlice(&[tokenId, pos as uint32, (pos + 1) as uint32, 0], &[4])
            tensor.pushCapturePool(tensor.newCaptureMemory())
            let maybe = self.model.lm.forwardDecodeIndirect(&stateBuf, &mut self.cache)
            match maybe {
                None => {
                    let _ = tensor.popCapturePool()
                    self.decodeGraph = DecodeGraphState.Unsupported
                    return Ok(None)
                }
                Some((hidden, _)) => {
                    let logits = self.model.lm.scores(&hidden)
                    let argmax = tensor.argmaxFlat(&logits)
                    self.ids.push(tokenId)
                    let res = if wantLogits {
                        (logits.toVecBlocking()?, 0u32)
                    } else {
                        (Vec.new(), argmax.itemBlocking()?)
                    }
                    // Ensure all intermediate tensors are dropped back into CaptureMemory.
                    drop(argmax)
                    drop(logits)
                    drop(hidden)
                    let _ = tensor.finishBlocking()
                    let capMem = tensor.popCapturePool()
                    self.decodeGraph = DecodeGraphState.Warmup(capMem, stateBuf)
                    return Ok(Some(res))
                }
            }
        }

        // Token 2: capture graph using warm CaptureMemory (zero cuMemAlloc during capture!),
        // then immediately replay for this token.
        let prev = replace(&mut self.decodeGraph, DecodeGraphState.Init)
        let (capMem, sb) = match prev {
            DecodeGraphState.Warmup(m, s) => (m, s)
            _ => return Ok(None)
        }
        var stateBuf = sb
        let queue = self.model.device.defaultQueue()
        let _ = tensor.finishBlocking()
        tensor.pushCapturePool(capMem)
        if let Err(_) = queue.beginCapture() {
            let _ = tensor.popCapturePool()
            self.decodeGraph = DecodeGraphState.Unsupported
            return Ok(None)
        }
        let maybe = self.model.lm.forwardDecodeIndirect(&stateBuf, &mut self.cache)
        match maybe {
            None => {
                let _ = queue.endCapture()
                let _ = tensor.popCapturePool()
                self.cache.truncate(pos)
                self.decodeGraph = DecodeGraphState.Unsupported
                return Ok(None)
            }
            Some((hidden, ropeCap)) => {
                let logits = self.model.lm.scores(&hidden)
                let argmax = tensor.argmaxFlat(&logits)
                let graphRes = queue.endCapture()
                drop(hidden)
                let capturedMem = tensor.popCapturePool()
                // Capture recorded the ops without executing them; restore logical cache len before replay.
                self.cache.truncate(pos)
                match graphRes {
                    Err(_) => {
                        self.decodeGraph = DecodeGraphState.Unsupported
                        return Ok(None)
                    }
                    Ok(graph) => {
                        gpuErr(stateBuf.overwrite(&[tokenId, pos as uint32, (pos + 1) as uint32, 0]))?
                        gpuErr(graph.launch())?
                        self.cache.advanceAll(1)
                        self.ids.push(tokenId)
                        let res = if wantLogits {
                            (logits.toVecBlocking()?, 0u32)
                        } else {
                            (Vec.new(), argmax.itemBlocking()?)
                        }
                        self.decodeGraph = DecodeGraphState.Ready(DecodeGraph {
                            graph,
                            state: stateBuf,
                            logits,
                            argmax,
                            _memory: capturedMem,
                            cacheCapacity: cacheCap,
                            ropeCapacity: ropeCap,
                        })
                        return Ok(Some(res))
                    }
                }
            }
        }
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
        if ids.len() == 1 {
            if let Some((logits, _)) = self.tryDecodeGraph(ids[0], true)? {
                return Ok(logits)
            }
        }
        var out: Vec<float32> = Vec.new()
        var at: uint = 0
        while at < ids.len() {
            let end = (at + prefillStep).min(ids.len())
            let hidden = self.model.lm.forward(&ids[at..end], &mut self.cache)
            self.ids.extendFromSlice(&ids[at..end])
            if every {
                out.extendFromSlice(&self.model.lm.scores(&hidden).toVecBlocking()?[..])
            } else if end == ids.len() {
                let logits = if end - at == 1 {
                    self.model.lm.scores(&hidden)
                } else {
                    let last = tensor.on(&self.model.device).fromSlice(&[(end - at - 1) as uint32], &[1])
                    self.model.lm.scores(&hidden.take(&last))
                }
                out = logits.toVecBlocking()?
            }
            at = end
        }
        Ok(out)
    }

    /// Reads `ids` and returns the highest-scoring next token ID via on-GPU
    /// argmax (4-byte D2H instead of downloading the full vocabulary logits).
    public func feedArgmaxBlocking(&mut self, ids: &[uint32]) -> Result<uint32> {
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
        if ids.len() == 1 {
            if let Some((_, best)) = self.tryDecodeGraph(ids[0], false)? {
                return Ok(best)
            }
        }
        var at: uint = 0
        while at < ids.len() {
            let end = (at + prefillStep).min(ids.len())
            let hidden = self.model.lm.forward(&ids[at..end], &mut self.cache)
            self.ids.extendFromSlice(&ids[at..end])
            if end == ids.len() {
                let logits = if end - at == 1 {
                    self.model.lm.scores(&hidden)
                } else {
                    let last = tensor.on(&self.model.device).fromSlice(&[(end - at - 1) as uint32], &[1])
                    self.model.lm.scores(&hidden.take(&last))
                }
                return Ok(tensor.argmaxFlat(&logits).itemBlocking()?)
            }
            at = end
        }
        Ok(0)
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
