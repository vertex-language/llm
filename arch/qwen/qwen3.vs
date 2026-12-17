package qwen

import "gguf"
import "gpu"
import "llm"
import "nn"
import "tensor"
import arch from "llm/arch"
import {
    Activation, Attention, AttentionConfig, Embedding, GatedMlp, KvCache, Linear, Module, RmsNorm,
    RopeScaling, RotaryEmbedding, Rotation, WeightLoader,
} from "nn"
import { RopePairing, Tensor } from "tensor"

/// Qwen3: grouped attention with normalized queries and keys, and a SiLU MLP.
public struct Qwen3 {
    config: Config
    embed: Embedding
    layers: Vec<Block>
    norm: RmsNorm<float32>
    /// None when the embedding table is used again for the output.
    head: Option<Linear<float32>>
    rope: RotaryEmbedding
    device: gpu.Device
}

struct Block {
    attnNorm: RmsNorm<float32>
    attn: Attention<float32>
    mlpNorm: RmsNorm<float32>
    mlp: GatedMlp<float32>
}

implement Block {
    func load(w: &WeightLoader, c: &Config) -> nn.Result<Block> {
        let attention = AttentionConfig.new(c.hidden, c.heads)
            .withKvHeads(c.kvHeads)
            .withHeadDim(c.headDim)
            .withQkNorm(c.normEps)
        Ok(Block {
            attnNorm: RmsNorm.load(&w.scope("input_layernorm"), c.hidden, c.normEps)?,
            attn: Attention.load(&w.scope("self_attn"), &attention)?,
            mlpNorm: RmsNorm.load(&w.scope("post_attention_layernorm"), c.hidden, c.normEps)?,
            mlp: GatedMlp.load(&w.scope("mlp"), c.hidden, c.mlpHidden, Activation.Silu)?,
        })
    }

    func forward(&self, x: &Tensor<float32>, turn: &Rotation, cache: &mut KvCache, layer: uint) -> Tensor<float32> {
        let h = x + &self.attn.forwardCached(&self.attnNorm.forward(x), turn, cache, layer)
        &h + &self.mlp.forward(&self.mlpNorm.forward(&h))
    }
}

implement Qwen3 {
    public func load(ckpt: &gguf.Checkpoint, device: &gpu.Device) -> llm.Result<Qwen3> {
        let c = Config.fromGguf(ckpt)?
        let root = WeightLoader.new(ckpt, device).withNames(ggufNames())
        let w = root.scope("model")
        let embed = Embedding.load(&w.scope("embed_tokens"), c.vocabulary, c.hidden)?
        var layers: Vec<Block> = Vec.withCapacity(c.layers)
        for i in 0..c.layers {
            layers.push(Block.load(&w.scope("layers").at(i), &c)?)
        }
        let norm = RmsNorm.load(&w.scope("norm"), c.hidden, c.normEps)?
        let head = if root.has("lm_head.weight") {
            Some(Linear.load(&root.scope("lm_head"), c.hidden, c.vocabulary)?)
        } else {
            None
        }
        let unused = root.unused()
        if !unused.isEmpty() {
            return Err(llm.Error.InvalidModel(format("the file has {} weights qwen3 doesn't use, such as {}", unused.len(), unused[0])))
        }
        let rope = RotaryEmbedding.new(c.headDim, c.ropeBase, RopeScaling.None, RopePairing.Halves, device)
        Ok(Qwen3 { config: c, embed, layers, norm, head, rope, device: device.clone() })
    }
}

implement arch.CausalLm for Qwen3 {
    func dims(&self) -> arch.Dims {
        let c = &self.config
        arch.Dims { vocabulary: c.vocabulary, layers: c.layers, kvHeads: c.kvHeads, headDim: c.headDim, contextLen: c.contextLen }
    }

    func forward(&self, ids: &[uint32], cache: &mut KvCache) -> Tensor<float32> {
        let turn = self.rope.at(cache.len(), ids.len())
        var x: Tensor<float32> = self.embed.forward(&tensor.on(&self.device).fromSlice(ids, &[1, ids.len()]))
        for i in 0..self.layers.len() {
            x = self.layers[i].forward(&x, &turn, cache, i)
        }
        self.norm.forward(&x).reshape(&[ids.len(), self.config.hidden])
    }

    func scores(&self, hidden: &Tensor<float32>) -> Tensor<float32> {
        match &self.head {
            Some(h) => h.forward(hidden)
            None => self.embed.asLinear(hidden)
        }
    }

    func stopTokens(&self) -> &static [&static string] {
        &["<|im_end|>", "<|endoftext|>"]
    }

    func thinkTags(&self) -> Option<(&static string, &static string)> {
        Some(("<think>", "</think>"))
    }
}
