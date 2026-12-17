/// Alibaba's Qwen models.
package qwen

import "gguf"
import "llm"
import arch from "llm/arch"

/// A Qwen3 model's settings, from its file.
@derive(Clone, Copy, Debug)
public struct Config {
    public vocabulary: uint
    public hidden: uint
    public layers: uint
    public heads: uint
    public kvHeads: uint
    public headDim: uint
    public mlpHidden: uint
    public normEps: float32
    public ropeBase: float64
    public contextLen: uint
}

implement Config {
    public func fromGguf(ckpt: &gguf.Checkpoint) -> llm.Result<Config> {
        let h = ckpt.header()
        // Longer contexts than it was trained for, which `nn` could do but
        // nobody has asked for yet.
        match h.archString("rope.scaling.type") {
            None | Some("none") => {}
            Some(t) => return Err(llm.Error.InvalidModel(format("qwen3 with {t} rope scaling isn't supported")))
        }
        let vocabulary = match ckpt.info("token_embd.weight") {
            Some(t) if t.shape().len() == 2 => t.shape()[0]
            _ => return Err(llm.Error.InvalidModel(String.from("the file has no token_embd.weight table")))
        }
        let hidden = arch.setting(h, "embedding_length")?
        let heads = arch.setting(h, "attention.head_count")?
        let Some(normEps) = h.archF32("attention.layer_norm_rms_epsilon") else {
            return Err(llm.Error.InvalidModel(String.from("the file has no attention.layer_norm_rms_epsilon")))
        }
        let kvHeads = h.archU64("attention.head_count_kv").unwrapOr(heads as uint64) as uint
        if kvHeads == 0 || heads % kvHeads != 0 {
            return Err(llm.Error.InvalidModel(format("{heads} heads can't share {kvHeads} key heads")))
        }
        Ok(Config {
            vocabulary,
            hidden,
            layers: arch.setting(h, "block_count")?,
            heads,
            kvHeads,
            headDim: h.archU64("attention.key_length").unwrapOr((hidden / heads) as uint64) as uint,
            mlpHidden: arch.setting(h, "feed_forward_length")?,
            normEps,
            ropeBase: h.archF32("rope.freq_base").unwrapOr(1.0e6) as float64,
            contextLen: arch.setting(h, "context_length")?,
        })
    }
}
