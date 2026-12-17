package llm

import "jinja"
import { Environment, Value } from "jinja"
import { Instant } from "time"
import { EncodeOptions } from "tokenizer"

/// Who a message is from.
@derive(Clone, Copy, PartialEq, Eq, Debug)
public enum Role {
    System
    User
    Assistant
}

implement Role {
    public func asStr(self) -> &static string {
        match self {
            Role.System => "system"
            Role.User => "user"
            Role.Assistant => "assistant"
        }
    }
}

/// One message of a conversation.
@derive(Clone, PartialEq, Eq, Debug)
public struct Message {
    role: Role
    text: string
}

implement Message {
    public func system(text: &string) -> Message { Message { role: Role.System, text: String.from(text) } }
    public func user(text: &string) -> Message { Message { role: Role.User, text: String.from(text) } }
    public func assistant(text: &string) -> Message { Message { role: Role.Assistant, text: String.from(text) } }

    public func role(&self) -> Role { self.role }
    public func text(&self) -> &string { self.text.asStr() }
}

/// A conversation. Each reply reads only what's new since the last one.
///
/// ```vertex
/// var chat = model.newChat()?.withSystem("Answer in one sentence.")
/// var stream = chat.sendStreamBlocking("Why is the sky blue?")?
/// while let Some(ev) = stream.nextBlocking()? {
///     if let Event.Text(t) = ev { print("{t}") }
/// }
/// ```
///
/// A message is part of the prompt, and text in it that spells one of the
/// model's control tokens, such as `<|im_end|>`, counts as that token.
public struct Chat<m> {
    session: Session<m>
    messages: Vec<Message>
}

implement<m> Chat<m> {
    internal func new(model: &m Model) -> Result<Chat<m>> {
        Ok(Chat { session: Session.new(model)?, messages: Vec.new() })
    }

    /// Instructions for the whole conversation, in place of any before.
    public func withSystem(var self, text: &string) -> Chat<m> {
        if self.messages.first().isSomeAnd(func(m) { m.role == Role.System }) {
            self.messages.remove(0)
        }
        self.messages.insert(0, Message.system(text))
        self
    }

    /// Starts from an earlier conversation.
    public func withMessages(var self, messages: Vec<Message>) -> Chat<m> {
        self.messages = messages
        self
    }

    public func messages(&self) -> &[Message] {
        &self.messages[..]
    }

    /// Forgets everything but the instructions.
    public func clear(&mut self) {
        self.messages.retain(func(m) { m.role == Role.System })
    }

    /// Sends a message and waits for the whole reply.
    public func sendBlocking(&mut self, text: &string) -> Result<Response> {
        self.sendWithBlocking(text, &GenerateOptions.new())
    }

    public func sendWithBlocking(&mut self, text: &string, opts: &GenerateOptions) -> Result<Response> {
        self.sendStreamWithBlocking(text, opts)?.collectBlocking()
    }

    /// Sends a message and returns its reply as it's generated.
    public func sendStreamBlocking<a>(&a mut self, text: &string) -> Result<ResponseStream<a, m>> {
        self.sendStreamWithBlocking(text, &GenerateOptions.new())
    }

    /// On an error, such as a full context, the message isn't added.
    public func sendStreamWithBlocking<a>(&a mut self, text: &string, opts: &GenerateOptions) -> Result<ResponseStream<a, m>> {
        self.messages.push(Message.user(text))
        let (scores, usage) = match self.prefill(opts) {
            Ok(r) => r
            Err(e) => {
                self.messages.pop()
                return Err(e)
            }
        }
        Ok(ResponseStream.new(&mut self.session, &mut self.messages, opts, scores, usage))
    }

    func prefill(&mut self, opts: &GenerateOptions) -> Result<(Vec<float32>, Usage)> {
        let start = Instant.now()
        let model = self.session.model()
        let prompt = model.renderPrompt(&self.messages[..], opts.thinking)?
        let encode = EncodeOptions.new().withAddSpecialTokens(false)
        let ids = model.tokenizer.encodeWith(prompt.asStr(), &encode)?.intoIds()
        if ids.isEmpty() {
            return Err(Error.Template(String.from("it made an empty prompt")))
        }
        let (scores, reused) = self.session.replaceBlocking(&ids[..])?
        Ok((scores, Usage {
            promptTokens: ids.len(), reusedTokens: reused, outputTokens: 0,
            prefillMs: start.elapsed().asSecsF64() * 1000.0, decodeMs: 0.0,
        }))
    }
}

implement Model {
    /// The text the model reads for a conversation, up to where its reply
    /// starts, from the template in its file.
    public func renderPrompt(&self, messages: &[Message], thinking: ThinkingMode) -> Result<string> {
        let Some(template) = &self.template else {
            return Err(Error.Template(String.from("the model doesn't have one, so it can't chat; use newSession")))
        }
        var list: Vec<Value> = Vec.withCapacity(messages.len())
        for m in messages {
            var o = jinja.Map.new()
            o.insert(String.from("role"), Value.String(String.from(m.role.asStr())))
            o.insert(String.from("content"), Value.String(m.text.clone()))
            list.push(Value.Object(o))
        }
        var ctx = jinja.Map.new()
        ctx.insert(String.from("messages"), Value.Array(list))
        ctx.insert(String.from("add_generation_prompt"), Value.Bool(true))
        for (name, id) in [("bos_token", self.tokenizer.bosId()), ("eos_token", self.tokenizer.eosId())] {
            let text = id.andThen(func(id) { self.tokenizer.idToToken(id) }).unwrapOr("")
            ctx.insert(String.from(name), Value.String(String.from(text)))
        }
        if thinking != ThinkingMode.Auto {
            ctx.insert(String.from("enable_thinking"), Value.Bool(thinking == ThinkingMode.Enabled))
        }
        let env = Environment.forChatTemplates()
        Ok(env.compile(template.asStr())?.render(&Value.Object(ctx))?)
    }
}
