"""Qwen3 in plain PyTorch, and a small GGUF reader and writer: what `llm`'s
results are checked against. Shares no code with it.

    python3 etc/reference.py tiny           # tests/data/tiny.gguf and tests/goldens.vs
    python3 etc/reference.py real MODEL     # tests/live_goldens.vs, from the real Qwen3-0.6B

Needs PyTorch.
"""
import mmap
import os
import struct
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS = os.path.join(HERE, "..", "tests")

# GGUF's value types.
U32, I32, F32, BOOL, STRING, ARRAY, U64 = 4, 5, 6, 7, 8, 9, 10
SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
# GGUF's tensor types.
TENSORS = {0: torch.float32, 1: torch.float16, 30: torch.bfloat16}


class Gguf:
    def __init__(self, path):
        self.file = open(path, "rb")
        self.data = mmap.mmap(self.file.fileno(), 0, access=mmap.ACCESS_COPY)
        self.at = 0
        assert self.take("4s") == b"GGUF"
        assert self.take("I") == 3
        tensors, keys = self.take("Q"), self.take("Q")
        self.meta = {}
        for _ in range(keys):
            k = self.string()
            self.meta[k] = self.value(self.take("I"))
        self.infos = {}
        for _ in range(tensors):
            name = self.string()
            dims = [self.take("Q") for _ in range(self.take("I"))]
            self.infos[name] = (dims[::-1], self.take("I"), self.take("Q"))
        align = self.meta.get("general.alignment", 32)
        self.start = (self.at + align - 1) // align * align

    def take(self, fmt):
        (v,) = struct.unpack_from("<" + fmt, self.data, self.at)
        self.at += struct.calcsize("<" + fmt)
        return v

    def string(self):
        n = self.take("Q")
        self.at += n
        return self.data[self.at - n:self.at].decode("utf-8", "replace")

    def value(self, kind):
        if kind == STRING:
            return self.string()
        if kind == ARRAY:
            inner, n = self.take("I"), self.take("Q")
            return [self.value(inner) for _ in range(n)]
        return self.take(SCALARS[kind])

    def weight(self, name, dtype):
        shape, kind, offset = self.infos[name]
        n = 1
        for d in shape:
            n *= d
        t = torch.frombuffer(self.data, dtype=TENSORS[kind], count=n, offset=self.start + offset)
        return t.reshape(shape).to(dtype)


def write_gguf(path, meta, tensors):
    def s(x):
        b = x.encode()
        return struct.pack("<Q", len(b)) + b

    def val(kind, v):
        if kind == STRING:
            return s(v)
        if kind == ARRAY:
            inner, items = v
            return struct.pack("<IQ", inner, len(items)) + b"".join(val(inner, i) for i in items)
        return struct.pack("<" + SCALARS[kind], v)

    kinds = {v: k for k, v in TENSORS.items()}
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(meta))
    for k, (kind, v) in meta.items():
        head += s(k) + struct.pack("<I", kind) + val(kind, v)
    body = b""
    for name, t in tensors.items():
        body += b"\0" * (-len(body) % 32)
        head += s(name) + struct.pack("<I", t.dim())
        head += b"".join(struct.pack("<Q", d) for d in reversed(t.shape))
        head += struct.pack("<IQ", kinds[t.dtype], len(body))
        body += bytes(t.contiguous().view(torch.uint8).flatten().tolist())
    head += b"\0" * (-len(head) % 32)
    with open(path, "wb") as f:
        f.write(head + body)


def rms_norm(x, w, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def rotate(x, base):
    """x: [heads, seq, dim]. Value i turns with value i + dim/2."""
    seq, dim = x.shape[1:]
    freq = base ** (-torch.arange(0, dim, 2, dtype=torch.float64) / dim)
    angle = torch.outer(torch.arange(seq, dtype=torch.float64), freq)
    cos, sin = angle.cos().to(x.dtype), angle.sin().to(x.dtype)
    a, b = x[..., : dim // 2], x[..., dim // 2:]
    return torch.cat([a * cos - b * sin, a * sin + b * cos], -1)


@torch.no_grad()
def scores(g, ids, dtype):
    """The score of every token after each of `ids`: [len(ids), vocabulary]."""
    m = {k.split(".", 1)[1]: v for k, v in g.meta.items() if k.startswith("qwen3.")}
    heads, kv, dim = m["attention.head_count"], m["attention.head_count_kv"], m["attention.key_length"]
    eps, base, seq = m["attention.layer_norm_rms_epsilon"], m["rope.freq_base"], len(ids)
    embed = g.weight("token_embd.weight", dtype)
    x = embed[torch.tensor(ids)]
    for i in range(m["block_count"]):
        w = lambda n: g.weight(f"blk.{i}.{n}.weight", dtype)
        h = rms_norm(x, w("attn_norm"), eps)
        q = (h @ w("attn_q").T).view(seq, heads, dim)
        k = (h @ w("attn_k").T).view(seq, kv, dim)
        v = (h @ w("attn_v").T).view(seq, kv, dim).transpose(0, 1)
        q = rotate(rms_norm(q, w("attn_q_norm"), eps).transpose(0, 1), base)
        k = rotate(rms_norm(k, w("attn_k_norm"), eps).transpose(0, 1), base)
        k, v = (t.repeat_interleave(heads // kv, 0) for t in (k, v))
        y = torch.nn.functional.scaled_dot_product_attention(q[None], k[None], v[None], is_causal=True)[0]
        x = x + y.transpose(0, 1).reshape(seq, heads * dim) @ w("attn_output").T
        h = rms_norm(x, w("ffn_norm"), eps)
        x = x + (torch.nn.functional.silu(h @ w("ffn_gate").T) * (h @ w("ffn_up").T)) @ w("ffn_down").T
    x = rms_norm(x, g.weight("output_norm.weight", dtype), eps)
    head = g.weight("output.weight", dtype) if "output.weight" in g.infos else embed
    return x @ head.T


def constant(name, kind, values, per_line=8):
    show = (lambda v: f"{v:.7g}" if "." in f"{v:.7g}" or "e" in f"{v:.7g}" else f"{v:.1f}") if kind == "float32" else str
    lines = [", ".join(show(v) for v in values[i:i + per_line]) for i in range(0, len(values), per_line)]
    return f"const {name}: [{kind}; {len(values)}] = [\n" + "".join(f"    {l},\n" for l in lines) + "]\n"


TEMPLATE = (
    "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n"
    "{% if enable_thinking is defined and enable_thinking is false %}<think>\n\n</think>\n\n{% endif %}{% endif %}"
)


def tiny():
    # One token per printable byte, as GPT-2 spells them, one merge, and the
    # tokens Qwen's chats need.
    tokens = [chr(c) for c in range(33, 127)] + ["Ġ", "Ċ", "he"]
    special = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>"]
    kinds = [1] * len(tokens) + [3, 3, 3, 4, 4]
    tokens += special
    vocab, hidden, heads, kv, dim, mlp = len(tokens), 32, 4, 2, 12, 48
    meta = {
        "general.architecture": (STRING, "qwen3"),
        "general.name": (STRING, "tiny, with made-up weights"),
        "qwen3.block_count": (U32, 2),
        "qwen3.context_length": (U32, 600),
        "qwen3.embedding_length": (U32, hidden),
        "qwen3.feed_forward_length": (U32, mlp),
        "qwen3.attention.head_count": (U32, heads),
        "qwen3.attention.head_count_kv": (U32, kv),
        "qwen3.attention.key_length": (U32, dim),
        "qwen3.attention.value_length": (U32, dim),
        "qwen3.attention.layer_norm_rms_epsilon": (F32, 1e-6),
        "qwen3.rope.freq_base": (F32, 1e6),
        "tokenizer.ggml.model": (STRING, "gpt2"),
        "tokenizer.ggml.pre": (STRING, "qwen2"),
        "tokenizer.ggml.tokens": (ARRAY, (STRING, tokens)),
        "tokenizer.ggml.token_type": (ARRAY, (I32, kinds)),
        "tokenizer.ggml.merges": (ARRAY, (STRING, ["h e"])),
        "tokenizer.ggml.eos_token_id": (U32, tokens.index("<|im_end|>")),
        "tokenizer.ggml.padding_token_id": (U32, tokens.index("<|endoftext|>")),
        "tokenizer.ggml.add_bos_token": (BOOL, False),
        "tokenizer.chat_template": (STRING, TEMPLATE),
    }
    torch.manual_seed(1)
    b = lambda r, c: (torch.randn(r, c) * 1.5 / c ** 0.5).to(torch.bfloat16)
    n = lambda d: 1 + 0.2 * torch.randn(d)
    # A large table, so that the scores are far enough apart to pick from.
    t = {"token_embd.weight": (torch.randn(vocab, hidden)).to(torch.bfloat16), "output_norm.weight": n(hidden)}
    for i in range(2):
        t.update({f"blk.{i}.{k}.weight": v for k, v in {
            "attn_norm": n(hidden), "attn_q": b(heads * dim, hidden), "attn_k": b(kv * dim, hidden),
            "attn_v": b(kv * dim, hidden), "attn_output": b(hidden, heads * dim), "attn_q_norm": n(dim),
            "attn_k_norm": n(dim), "ffn_norm": n(hidden), "ffn_gate": b(mlp, hidden),
            "ffn_up": b(mlp, hidden), "ffn_down": b(hidden, mlp),
        }.items()})
    path = os.path.join(TESTS, "data", "tiny.gguf")
    write_gguf(path, meta, t)
    g = Gguf(path)
    ids = [7, 42, 98, 3, 42, 60, 11]
    s = scores(g, ids, torch.float64)
    print("float32 is", (scores(g, ids, torch.float32) - s).abs().max().item(), "away")
    out = "// Written by etc/reference.py with PyTorch " + torch.__version__ + ". Don't edit.\npackage llm_tests\n\n"
    out += constant("tinyIds", "uint32", ids) + "\n" + constant("tinyScores", "float32", s.flatten().tolist())
    write("goldens.vs", out)


def real(path):
    g = Gguf(path)
    tokens = g.meta["tokenizer.ggml.tokens"]
    find = {t: i for i, t in enumerate(tokens)}
    words = ["<|im_start|>", "user", "Ċ", "What", "Ġis", "Ġthe", "Ġcapital", "Ġof",
             "ĠFrance", "?", "<|im_end|>", "Ċ", "<|im_start|>", "assistant", "Ċ"]
    prompt = [find[w] for w in words]
    s = scores(g, prompt, torch.float32)
    exact = scores(g, prompt, torch.float64)
    print("float32 is", (s - exact).abs().max().item(), "away; scores span", exact.min().item(), exact.max().item())
    some = list(range(0, s.shape[1], 9973))
    ids, reply = list(prompt), []
    for _ in range(24):
        reply.append(int(scores(g, ids, torch.float32)[-1].argmax()))
        ids.append(reply[-1])
    print("".join(tokens[i] for i in reply).replace("Ġ", " ").replace("Ċ", "\n"))
    out = "// Written by etc/reference.py with PyTorch " + torch.__version__ + " from Qwen3-0.6B-BF16.gguf. Don't edit.\npackage llm_tests\n\n"
    out += constant("realPrompt", "uint32", prompt) + "\n/// The scores of these tokens, after each token of the prompt.\n"
    out += constant("realSome", "uint32", some) + constant("realScores", "float32", exact[:, some].flatten().tolist())
    out += "\n/// The best token after each token of the prompt, and its score.\n"
    out += constant("realBest", "uint32", exact.argmax(-1).tolist()) + constant("realBestScores", "float32", exact.max(-1).values.tolist())
    out += "\n/// The reply, always taking the best token.\n" + constant("realReply", "uint32", reply)
    write("live_goldens.vs", out)


def write(name, text):
    with open(os.path.join(TESTS, name), "w") as f:
        f.write(text)


if __name__ == "__main__":
    if sys.argv[1:] == ["tiny"]:
        tiny()
    elif len(sys.argv) == 3 and sys.argv[1] == "real":
        real(sys.argv[2])
    else:
        sys.exit(__doc__)
