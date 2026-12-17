/// The model families `llm` can run, one folder each.
package arch

import "gguf"
import "gpu"
import "llm"
import { KvCache } from "nn"
import { Tensor } from "tensor"
import qwen from "./qwen"

/// The sizes the rest of `llm` needs to know about a model.
@derive(Clone, Copy, Debug)
public struct Dims {
    public vocabulary: uint
    public layers: uint
    public kvHeads: uint
    public headDim: uint
    /// The longest context it was trained for.
    public contextLen: uint
}

/// A model that predicts the next token. Everything outside a family's folder
/// goes through this.
public trait CausalLm: Send + Sync {
    func dims(&self) -> Dims

    /// Reads `ids` after what's in the cache, which must have room for them,
    /// and returns `[ids.len(), hidden]`, normalized and ready for `scores`.
    func forward(&self, ids: &[uint32], cache: &mut KvCache) -> Tensor<float32>

    /// Optional GPU-graph-capturable single-token decode pass reading
    /// `[tokenId, pos, kvLen, 0]` from `state`. Returns `(hidden [1, hidden], ropeCapacity)`
    /// or `None` if this model shape does not support indirect graph capture.
    func forwardDecodeIndirect(&self, _state: &Tensor<uint32>, _cache: &mut KvCache) -> Option<(Tensor<float32>, uint)> {
        None
    }

    /// The score of every token in the vocabulary, for each row of `hidden`.
    func scores(&self, hidden: &Tensor<float32>) -> Tensor<float32>

    /// The tokens that end a reply, besides the file's own end token.
    func stopTokens(&self) -> &static [&static string]

    /// The tokens around the model's reasoning, if it reasons.
    func thinkTags(&self) -> Option<(&static string, &static string)>
}

/// Loads the weights of whichever family the file says it is.
public func load(ckpt: &gguf.Checkpoint, device: &gpu.Device) -> llm.Result<Box<dyn CausalLm>> {
    match ckpt.header().arch() {
        Some("qwen3") => {
            let model = qwen.Qwen3.load(ckpt, device)?
            Ok(Box.new(model) as Box<dyn CausalLm>)
        }
        Some(other) => Err(llm.Error.UnsupportedArchitecture(String.from(other)))
        None => Err(llm.Error.InvalidModel(String.from("the file doesn't say which architecture it is")))
    }
}

/// A setting the model can't run without, such as `block_count`.
public func setting(h: &gguf.Header, key: &string) -> llm.Result<uint> {
    match h.archU64(key) {
        Some(n) if n > 0 => Ok(n as uint)
        Some(_) => Err(llm.Error.InvalidModel(format("the file's {key} is 0")))
        None => Err(llm.Error.InvalidModel(format("the file has no {key}")))
    }
}
