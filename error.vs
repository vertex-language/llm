package llm

import "gguf"
import "hf"
import "jinja"
import "nn"
import "tensor"
import "tokenizer"
import { Debug, Display, Formatter, Result as FmtResult } from "fmt"
import { Result as CoreResult } from "result"

/// What can go wrong while opening a model or generating with it.
@derive(Debug)
public enum Error {
    /// No model has this name. The message says which names are close.
    ModelNotFound(string)
    /// `llm` doesn't have this model architecture.
    UnsupportedArchitecture(string)
    /// The file isn't a model `llm` can read.
    InvalidModel(string)
    /// The model has no chat template, or its template failed.
    Template(string)
    /// The conversation needs `needed` tokens, and the context holds `max`.
    ContextFull { needed: uint; max: uint }
    /// Finding or downloading the model failed.
    Hub(hf.Error)
    Gguf(gguf.Error)
    Tokenizer(tokenizer.Error)
    /// Loading weights failed, or the device ran out of memory.
    Nn(nn.Error)
    /// The device failed.
    Tensor(tensor.Error)
}

implement Display for Error {
    func fmt(&self, f: &mut Formatter) -> FmtResult {
        let s = match self {
            Error.ModelNotFound(m) => m.clone()
            Error.UnsupportedArchitecture(a) => format("models of type {a} aren't supported yet")
            Error.InvalidModel(m) => m.clone()
            Error.Template(m) => format("chat template: {m}")
            Error.ContextFull { needed, max } => format("the conversation needs {needed} tokens, and the context holds {max}")
            Error.Hub(e) => format("{e}")
            Error.Gguf(e) => format("{e}")
            Error.Tokenizer(e) => format("{e}")
            Error.Nn(e) => format("{e}")
            Error.Tensor(e) => format("{e}")
        }
        f.writeStr("llm: ")?
        f.writeStr(s.asStr())
    }
}

implement From<hf.Error> for Error {
    func from(e: hf.Error) -> Error { Error.Hub(e) }
}
implement From<gguf.Error> for Error {
    func from(e: gguf.Error) -> Error { Error.Gguf(e) }
}
implement From<tokenizer.Error> for Error {
    func from(e: tokenizer.Error) -> Error { Error.Tokenizer(e) }
}
implement From<jinja.Error> for Error {
    func from(e: jinja.Error) -> Error { Error.Template(format("{e}")) }
}
implement From<nn.Error> for Error {
    func from(e: nn.Error) -> Error {
        match e {
            nn.Error.ContextFull { needed, max } => Error.ContextFull { needed, max }
            e => Error.Nn(e)
        }
    }
}
implement From<tensor.Error> for Error {
    func from(e: tensor.Error) -> Error { Error.Tensor(e) }
}

/// `Result<T, llm.Error>`.
public type Result<T> = CoreResult<T, Error>
