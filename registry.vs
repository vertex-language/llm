package llm

import "hf"

/// A model `llm` knows by a short name.
@derive(Clone, Copy, Debug)
public struct ModelSpec {
    /// Such as `qwen3:0.6b`: a family and a size.
    public name: &static string
    /// The Hugging Face repository its files are in.
    public repo: &static string
    /// The commit they're pinned to, so a name always means the same bytes.
    public revision: &static string
    /// Its files, the default one first.
    public files: &static [ModelFile]
}

/// One file of a model, with its weights in one format.
@derive(Clone, Copy, Debug)
public struct ModelFile {
    /// What follows `@` in a name, such as `bf16`.
    public quant: &static string
    public path: &static string
    public bytes: uint64
}

/// Only models that run today, and only files whose weights `nn` can use.
static MODELS: [ModelSpec; 1] = [
    ModelSpec {
        name: "qwen3:0.6b",
        repo: "unsloth/Qwen3-0.6B-GGUF",
        revision: "50968a4468ef4233ed78cd7c3de230dd1d61a56b",
        files: &[ModelFile { quant: "bf16", path: "Qwen3-0.6B-BF16.gguf", bytes: 1198182848 }],
    },
]

/// Other names for a family: the newest generation, without its number.
static ALIASES: [(&static string, &static string); 1] = [("qwen", "qwen3")]

/// Every model with a short name.
public func models() -> &static [ModelSpec] {
    &MODELS
}

/// Where a model's file is.
@derive(Clone, PartialEq, Eq, Debug)
public enum ModelRef {
    /// A GGUF file on this machine.
    File(string)
    /// A file in a Hugging Face repository. Without `file`, the repository
    /// must have exactly one GGUF file.
    Hub { repo: string; revision: string; file: Option<string> }
}

/// Works out what `name` means, without the network:
///
/// - `qwen3:0.6b`, or `qwen3:0.6b@bf16` for one format: a model in `models()`
/// - `hf://org/repo/file.gguf`, or `hf://org/repo@revision/file.gguf`
/// - `./model.gguf`: a file
public func resolve(name: &string) -> Result<ModelRef> {
    if name.startsWith("hf:") {
        let uri = hf.Uri.parse(name)?
        if uri.repoType() != hf.RepoType.Model {
            return Err(Error.ModelNotFound(format("{name} isn't a model repository")))
        }
        return Ok(ModelRef.Hub {
            repo: uri.repoId().id(),
            revision: String.from(uri.revision()),
            file: uri.path().map(func(p) { String.from(p) }),
        })
    }
    if name.endsWith(".gguf") || name.startsWith("/") || name.startsWith("./") || name.startsWith("../") {
        return Ok(ModelRef.File(String.from(name)))
    }

    let lower = name.toLowercase()
    let (model, quant) = match lower.find("@") {
        Some(i) => (&lower[..i], Some(&lower[i + 1..]))
        None => (lower.asStr(), None)
    }
    let (family, size) = match model.find(":") {
        Some(i) => (&model[..i], &model[i..])
        None => (model, "")
    }
    var full = String.from(family)
    for (alias, to) in &ALIASES {
        if family == *alias {
            full = String.from(*to)
        }
    }
    full.pushStr(size)
    for m in &MODELS {
        if m.name != full.asStr() {
            continue
        }
        for f in m.files {
            if quant.isNone() || quant == Some(f.quant) {
                return Ok(ModelRef.Hub { repo: String.from(m.repo), revision: String.from(m.revision), file: Some(String.from(f.path)) })
            }
        }
        let have: Vec<&string> = m.files.iter().map(func(f) { f.quant }).collect()
        return Err(Error.ModelNotFound(format("{} comes as {}, not {}", m.name, have.join(", "), quant.unwrapOr(""))))
    }
    let known: Vec<&string> = MODELS.iter().map(func(m) { m.name }).collect()
    Err(Error.ModelNotFound(format("no model named {name}: use one of {}, an hf:// link, or a path to a .gguf file", known.join(", "))))
}
