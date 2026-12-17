# llm

Runs language models locally in [Vertex](https://github.com/vertex-language/vertex): fetches a model by name, chats with it, and streams the reply, on Metal, CUDA, HIP, or the CPU.

## Installation

Install [Vertex](https://github.com/vertex-language/vertex) if you haven't yet:

```bash
# Linux and macOS
curl -fsSL https://vertex-language.github.io/install.sh | sh
```

```powershell
# Windows (PowerShell)
irm https://vertex-language.github.io/install.ps1 | iex
```

Then add `llm` to your module:

```bash
vertex add llm
```

## Usage

```vertex
import "llm"

func main() -> llm.Result<()> {
    // Downloads 1.2 GB the first time.
    let model = llm.openBlocking("qwen3:0.6b")?
    let reply = model.generateBlocking("Why is the sky blue?")?
    println("{}", reply.text())
    Ok(())
}
```

Or add `llm` manually in `vs.mod`:

```pkl
deps {
    llm = "*"
}
```

### Models

| Name | File | Size |
| --- | --- | --- |
| `qwen3:0.6b` (also `qwen:0.6b`) | `Qwen3-0.6B-BF16.gguf` from [unsloth/Qwen3-0.6B-GGUF](https://huggingface.co/unsloth/Qwen3-0.6B-GGUF) | 1.2 GB |

A name is pinned to one commit of its repository, so it always means the same file. `llm.models()` lists them. `open` also takes:

- `hf://org/repo/model.gguf`, or `hf://org/repo@revision/model.gguf`
- `./model.gguf`, a file on disk

Either way it has to be a Qwen3 model (not mixture-of-experts) in one GGUF file, with `BF16`, `F16` or `F32` weights. Quantized files such as `Q4_K_M` don't work yet.

Downloads go through [`hf`](https://github.com/vertex-language/hf) into the cache Hugging Face's own tools use.

### Speed

`qwen3:0.6b`, with its unquantized weights, on an M1:

| | Metal | CPU (`VERTEX_GPU=cpu`) |
| --- | --- | --- |
| Reading a 256-token prompt | about 420 tokens per second | about 8 |
| Writing | about 26 tokens per second | about 5 |

Use `--release`.

### Streaming a Conversation

```vertex
import "llm"
import { Event, GenerateOptions } from "llm"

func talk(model: &llm.Model) -> llm.Result<()> {
    var chat = model.newChat()?.withSystem("Answer in one sentence.")
    let opts = GenerateOptions.new().withTemperature(0.6).withMaxTokens(500)

    var stream = chat.sendStreamWithBlocking("What is a KV cache?", &opts)?
    while let Some(ev) = stream.nextBlocking()? {
        match ev {
            Event.Thinking(t) => eprint("{t}")      // reasoning, kept apart from the answer
            Event.Text(t) => print("{t}")
            Event.Done(usage, _) => eprintln("\n{:.1} tokens/s", usage.tokensPerSec())
        }
    }
    Ok(())
}
```

The next message in a chat reads only what's new. `withThinking(ThinkingMode.Disabled)` skips the reasoning, and `withSeed` or `withTemperature(0.0)` makes a reply repeatable.

A context holds 8192 tokens unless `LoadOptions.withContextLen` says otherwise, and its memory grows as it fills.

### Tokens and Scores

`Session` is the level below chats: tokens in, a score for every possible next token out.

```vertex
import "llm"

func score(model: &llm.Model) -> llm.Result<()> {
    var s = model.newSession()?
    let ids = model.tokenizer().encodeIds("The capital of France is")?
    let scores = s.feedBlocking(&ids[..])?
    println("{} scores after {} tokens", scores.len(), s.ids().len())
    Ok(())
}
```

Only opening a model has an `async` form, `llm.open`. Generating blocks its thread.

## Examples

```bash
vertex run --release ./examples/chat -- qwen3:0.6b                  # a conversation
vertex run --release ./examples/chat -- qwen3:0.6b "Say hello."     # one reply
vertex run ./examples/models                                        # models with short names
```

## Testing

```bash
vertex test                                  # with a tiny model in tests/data
LLM_LIVE_TESTS=1 vertex test --release       # also the real Qwen3-0.6B (downloads 1.2 GB)
python3 etc/reference.py                     # how to regenerate the expected values (needs PyTorch)
```

## License

MIT — see [LICENSE](LICENSE).
