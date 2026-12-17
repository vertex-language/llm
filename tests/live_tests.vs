// The real Qwen3-0.6B against PyTorch. Downloads 1.2 GB the first time, so it
// only runs when asked:
//
//     LLM_LIVE_TESTS=1 vertex test --release
package llm_tests

import "env"
import "llm"
import "nn"
import "task"
import { GenerateOptions, LoadOptions, StopReason, ThinkingMode } from "llm"

@test
func qwen3MatchesPyTorch() {
    if env.get("LLM_LIVE_TESTS").isNone() {
        return
    }
    let model = llm.openWithBlocking("qwen3:0.6b", &LoadOptions.new().withCacheEncoding(nn.Encoding.F32)).unwrap()

    // The prompt, through our tokenizer and the file's own template.
    let messages = [llm.Message.user("What is the capital of France?")]
    let prompt = model.renderPrompt(&messages, ThinkingMode.Auto).unwrap()
    assertEq(model.tokenizer().encodeIds(prompt.asStr()).unwrap(), realPrompt.toVec())

    var s = model.newSession().unwrap()
    let scores = s.feedAllBlocking(&realPrompt).unwrap()
    let vocabulary = scores.len() / realPrompt.len()
    var far: float32 = 0.0
    for i in 0..realPrompt.len() {
        let row = &scores[i * vocabulary..(i + 1) * vocabulary]
        for j in 0..realSome.len() {
            let d = (row[realSome[j] as uint] - realScores[i * realSome.len() + j]).abs()
            if !(d <= far) { far = d }
        }
        let d = (row[realBest[i] as uint] - realBestScores[i]).abs()
        if !(d <= far) { far = d }
        for v in row {
            assert(*v <= realBestScores[i] + 0.01, "after token {i}: {v} beats {}", realBestScores[i])
        }
    }
    println("furthest score from PyTorch: {far}")
    // PyTorch's own float32 is 1e-4 from its float64, which these are.
    assert(far < 1e-3, "{far}")

    // One token at a time, through the cache as `open` sets it up.
    let model = task.blockOn(llm.open("qwen3:0.6b")).unwrap()
    var s = model.newSession().unwrap()
    var next = s.feedBlocking(&realPrompt).unwrap()
    for (i, &want) in realReply.iter().enumerate() {
        var best: uint = 0
        for j in 0..next.len() {
            if next[j] > next[best] { best = j }
        }
        assertEq(best as uint32, want, "reply token {i}")
        next = s.feedBlocking(&[want]).unwrap()
    }

    let opts = GenerateOptions.new().withTemperature(0.0).withMaxTokens(60).withThinking(ThinkingMode.Disabled)
    let r = model.generateWithBlocking("What is the capital of France?", &opts).unwrap()
    println("{}", r.text())
    assert(r.text().contains("Paris"))
    assertEq((r.thinking(), r.stopReason()), ("", StopReason.EndOfTurn))
}
