/// Runs language models: fetches one by name, and generates text with it.
///
/// ```vertex
/// import "llm"
///
/// let model = llm.openBlocking("qwen3:0.6b")?
/// let reply = model.generateBlocking("Why is the sky blue?")?
/// println("{}", reply.text())
/// ```
///
/// `open` downloads the model the first time, into the cache Hugging Face's
/// own tools use. `Model.newChat` holds a conversation, and streams replies.
/// `Model.newSession` is the level below: tokens in, scores out.
package llm

import "gguf"
import "gpu"
import "hf"
import "tensor"
import { Mutex } from "sync"
import arch, { CausalLm } from "./arch"
import { CacheOptions, Encoding, KvCache } from "nn"
import { Path } from "path"
import { Tokenizer } from "tokenizer"

/// How to open a model. `LoadOptions.new()` is what `open` uses.
@derive(Clone)
public struct LoadOptions {
    hub: Option<hf.Client>
    device: Option<gpu.Device>
    contextLen: Option<uint>
    cacheEncoding: Encoding
}

/// Tokens a context holds unless `withContextLen` says otherwise. A model
/// may allow more, but its cache might not fit in memory.
const defaultContext: uint = 8192

implement LoadOptions {
    public func new() -> LoadOptions {
        LoadOptions { hub: None, device: None, contextLen: None, cacheEncoding: Encoding.F16 }
    }

    /// Downloads with this client: to show progress, work offline, or use
    /// another cache folder.
    public func withHub(var self, hub: hf.Client) -> LoadOptions {
        self.hub = Some(hub)
        self
    }

    public func withDevice(var self, device: gpu.Device) -> LoadOptions {
        self.device = Some(device)
        self
    }

    /// The most tokens a conversation can have: 8192 by default, and never
    /// more than the model was trained for.
    public func withContextLen(var self, n: uint) -> LoadOptions {
        self.contextLen = Some(n)
        self
    }

    /// The type the KV cache stores: `F16` by default.
    public func withCacheEncoding(var self, e: Encoding) -> LoadOptions {
        self.cacheEncoding = e
        self
    }
}

/// A model with its weights on a device, ready to generate.
public struct Model {
    lm: Box<dyn CausalLm>
    tokenizer: Tokenizer
    template: Option<string>
    device: gpu.Device
    architecture: string
    contextLen: uint
    cacheEncoding: Encoding
    /// Ends a reply.
    stopIds: Vec<uint32>
    /// Around the model's reasoning.
    thinkIds: Option<(uint32, uint32)>
    /// The KV cache of the last session to end, for the next one: making a
    /// cache allocates and zeroes every layer's keys and values, about 20 ms.
    spareCache: Mutex<Option<KvCache>>
}

/// Opens a model by a short name, an `hf://` link or a path: see `resolve`.
/// Only the download is asynchronous; loading the weights blocks.
public async func open(name: &string) -> Result<Model> {
    openWith(name, &LoadOptions.new()).await
}

public async func openWith(name: &string, opts: &LoadOptions) -> Result<Model> {
    let path = match resolve(name)? {
        ModelRef.File(p) => p
        ModelRef.Hub { repo, revision, file } => {
            let r = client(opts).model(repo.asStr())?.withRevision(revision.asStr())
            let file = match file {
                Some(f) => f
                None => onlyGguf(repo.asStr(), r.info().await?.files())?
            }
            String.from(r.downloadFile(file.asStr()).await?.asStr())
        }
    }
    openFile(path.asStr(), opts)
}

/// Blocking form of `open`.
public func openBlocking(name: &string) -> Result<Model> {
    openWithBlocking(name, &LoadOptions.new())
}

/// Blocking form of `openWith`.
public func openWithBlocking(name: &string, opts: &LoadOptions) -> Result<Model> {
    let path = match resolve(name)? {
        ModelRef.File(p) => p
        ModelRef.Hub { repo, revision, file } => {
            let r = client(opts).model(repo.asStr())?.withRevision(revision.asStr())
            let file = match file {
                Some(f) => f
                None => onlyGguf(repo.asStr(), r.infoBlocking()?.files())?
            }
            String.from(r.downloadFileBlocking(file.asStr())?.asStr())
        }
    }
    openFile(path.asStr(), opts)
}

func client(opts: &LoadOptions) -> hf.Client {
    match &opts.hub {
        Some(h) => h.clone()
        None => hf.Client.new()
    }
}

/// The GGUF file to use when a link doesn't name one.
func onlyGguf(repo: &string, files: &[string]) -> Result<string> {
    let found: Vec<&string> = files.iter().filter(func(f) { f.endsWith(".gguf") }).map(func(f) -> &string { f.asStr() }).collect()
    match found.len() {
        0 => Err(Error.ModelNotFound(format("{repo} has no GGUF files")))
        1 => Ok(String.from(found[0]))
        _ => Err(Error.ModelNotFound(format("{repo} has {} GGUF files: add one to the link, such as hf://{repo}/{}", found.len(), found[0])))
    }
}

func openFile(path: &string, opts: &LoadOptions) -> Result<Model> {
    let ckpt = gguf.Checkpoint.openBlocking(path)?
    let tokenizer = Tokenizer.fromGgufHeader(ckpt.header())?
    let device = match &opts.device {
        Some(d) => d.clone()
        None => tensor.defaultDevice().clone()
    }
    let lm = arch.load(&ckpt, &device)?
    let dims = lm.dims()

    var stopIds: Vec<uint32> = Vec.new()
    let fromFile = [tokenizer.eosId(), tokenizer.eotId()]
    let fromModel = lm.stopTokens().iter().map(func(t) { tokenizer.tokenToId(*t) })
    for id in fromFile.iter().copied().chain(fromModel) {
        if let Some(id) = id {
            if !stopIds.contains(&id) {
                stopIds.push(id)
            }
        }
    }
    let thinkIds = match lm.thinkTags() {
        Some((a, b)) => match (tokenizer.tokenToId(a), tokenizer.tokenToId(b)) {
            (Some(a), Some(b)) => Some((a, b))
            _ => None
        }
        None => None
    }
    Ok(Model {
        template: tokenizer.chatTemplate().map(func(t) { String.from(t) }),
        architecture: String.from(ckpt.header().arch().unwrapOr("")),
        contextLen: opts.contextLen.unwrapOr(defaultContext).min(dims.contextLen),
        cacheEncoding: opts.cacheEncoding,
        lm, tokenizer, device, stopIds, thinkIds,
        spareCache: Mutex.new(None),
    })
}

implement Model {
    /// The architecture its file names, such as `qwen3`.
    public func architecture(&self) -> &string {
        self.architecture.asStr()
    }

    /// The most tokens a conversation with it can have.
    public func contextLen(&self) -> uint {
        self.contextLen
    }

    public func device(&self) -> &gpu.Device {
        &self.device
    }

    public func tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    /// A new conversation.
    public func newChat<a>(&a self) -> Result<Chat<a>> {
        Chat.new(self)
    }

    /// An empty context, for reading tokens and scores directly.
    public func newSession<a>(&a self) -> Result<Session<a>> {
        Session.new(self)
    }

    /// Replies to one message.
    public func generateBlocking(&self, prompt: &string) -> Result<Response> {
        self.generateWithBlocking(prompt, &GenerateOptions.new())
    }

    public func generateWithBlocking(&self, prompt: &string, opts: &GenerateOptions) -> Result<Response> {
        self.newChat()?.sendWithBlocking(prompt, opts)
    }
}
