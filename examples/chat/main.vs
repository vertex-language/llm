// Talks to a model. Downloads it the first time.
//
//     vertex run --release ./examples/chat -- qwen3:0.6b                  a conversation
//     vertex run --release ./examples/chat -- qwen3:0.6b "Say hello."     one reply
package main

import "env"
import "hf"
import "llm"
import { BufReader, stdin } from "io"
import { Event, GenerateOptions, LoadOptions } from "llm"

func main() -> llm.Result<()> {
    let args: Vec<string> = env.args()
    let name = if args.len() > 1 { args[1].asStr() } else { "qwen3:0.6b" }
    let hub = hf.Client.new().withProgress(func(p: &hf.Progress) {
        if let Some(total) = p.total() {
            eprint("\r{} {} of {} MB", p.path(), p.done() / 1_000_000, total / 1_000_000)
            if p.done() >= total {
                eprintln("")
            }
        }
    })
    let model = llm.openWithBlocking(name, &LoadOptions.new().withHub(hub))?
    eprintln("{} on {}", name, model.device().name())

    var chat = model.newChat()?
    if args.len() > 2 {
        return reply(&mut chat, args[2].asStr())
    }
    var input = BufReader.new(stdin())
    loop {
        eprint("> ")
        var line = String.new()
        if input.readLineBlocking(&mut line).unwrapOr(0) == 0 {
            return Ok(())
        }
        if !line.trim().isEmpty() {
            reply(&mut chat, line.trim())?
        }
    }
}

func reply(chat: &mut llm.Chat, text: &string) -> llm.Result<()> {
    var stream = chat.sendStreamWithBlocking(text, &GenerateOptions.new().withMaxTokens(1024))?
    while let Some(ev) = stream.nextBlocking()? {
        match ev {
            Event.Thinking(t) => eprint("{t}")
            Event.Text(t) => print("{t}")
            Event.Done(u, why) => eprintln(
                "\n[{} tokens read in {:.1} s, {} written at {:.1} per second, {:?}]",
                u.promptTokens - u.reusedTokens, u.prefillMs / 1000.0, u.outputTokens, u.tokensPerSec(), why,
            )
        }
    }
    Ok(())
}
