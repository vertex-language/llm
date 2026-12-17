// Names, sampling, and whole conversations with a tiny model whose scores are
// checked against PyTorch.
package llm_tests

import "env"
import "fs"
import "gguf"
import "llm"
import "nn"
import "process"
import "task"
import { WriterBuilder } from "gguf"
import {
    Error, Event, GenerateOptions, LoadOptions, Message, Model, ModelRef, Role, SampleOptions,
    Sampler, StopReason, ThinkingMode,
} from "llm"

// ---- Names ----------------------------------------------------------------

func hub(name: &string) -> (string, string, Option<string>) {
    match llm.resolve(name).unwrap() {
        ModelRef.Hub { repo, revision, file } => (repo, revision, file)
        ModelRef.File(p) => panic("{name} is the file {p}")
    }
}

func notFound(name: &string) -> string {
    match llm.resolve(name) {
        Err(Error.ModelNotFound(m)) => m
        r => panic("{name} gave {:?}", r)
    }
}

@test
func shortNamesArePinned() {
    let (repo, revision, file) = hub("qwen3:0.6b")
    assertEq(repo.asStr(), "unsloth/Qwen3-0.6B-GGUF")
    assertEq(revision.len(), 40)
    assertEq(file, Some(String.from("Qwen3-0.6B-BF16.gguf")))
    for same in ["qwen:0.6b", "Qwen3:0.6B", "qwen3:0.6b@bf16", "QWEN:0.6b@BF16"] {
        assertEq(llm.resolve(same).unwrap(), llm.resolve("qwen3:0.6b").unwrap())
    }
    for m in llm.models() {
        assertEq(m.revision.len(), 40)
        assert(!m.files.isEmpty())
        assert(llm.resolve(m.name).isOk())
    }
}

@test
func unknownNamesSayWhatExists() {
    assert(notFound("qwen3").contains("qwen3:0.6b"))
    assert(notFound("gemma:1b").contains("qwen3:0.6b"))
    assert(notFound("qwen3:0.6b@q4").contains("bf16"))
    assert(llm.resolve("hf://datasets/a/b").isErr())
    assert(llm.resolve("hf://").isErr())
}

@test
func linksAndPathsAreUsedAsTheyAre() {
    let (repo, revision, file) = hub("hf://org/Repo@v2/sub/m.gguf")
    assertEq((repo.asStr(), revision.asStr(), file), ("org/Repo", "v2", Some(String.from("sub/m.gguf"))))
    assertEq(hub("hf://org/repo").2, None)
    for p in ["m.gguf", "./m", "/models/M.gguf", "../a:b@c"] {
        assertEq(llm.resolve(p).unwrap(), ModelRef.File(String.from(p)))
    }
}

// ---- Sampling -------------------------------------------------------------

const plain: SampleOptions = SampleOptions { temperature: 1.0, topK: 0, topP: 1.0, minP: 0.0, repeatPenalty: 1.0 }

/// How often each token is picked in 4000 tries.
func counts(o: SampleOptions, scores: &[float32], recent: &[uint32]) -> Vec<uint> {
    var s = Sampler.new(o, 7)
    var out: Vec<uint> = vec[0; scores.len()]
    for _ in 0..4000 {
        var copy = scores.toVec()
        out[s.pick(&mut copy[..], recent) as uint] += 1
    }
    out
}

@test
func samplingFollowsTheProbabilities() {
    // Probabilities 0.1, 0.4, 0.2 and 0.3.
    let scores: [float32; 4] = [0.1f32.ln(), 0.4f32.ln(), 0.2f32.ln(), 0.3f32.ln()]
    let near = func(got: Vec<uint>, want: [float64; 4]) {
        for i in 0..4 {
            assert((got[i] as float64 / 4000.0 - want[i]).abs() < 0.03, "{:?} for {:?}", got, want)
        }
    }
    near(counts(plain, &scores, &[]), [0.1, 0.4, 0.2, 0.3])
    near(counts(SampleOptions { topK: 2, ..plain }, &scores, &[]), [0.0, 4.0 / 7.0, 0.0, 3.0 / 7.0])
    near(counts(SampleOptions { topP: 0.6, ..plain }, &scores, &[]), [0.0, 4.0 / 7.0, 0.0, 3.0 / 7.0])
    near(counts(SampleOptions { topP: 0.0, ..plain }, &scores, &[]), [0.0, 1.0, 0.0, 0.0])
    near(counts(SampleOptions { minP: 0.4, ..plain }, &scores, &[]), [0.0, 4.0 / 9.0, 2.0 / 9.0, 3.0 / 9.0])
    near(counts(SampleOptions { temperature: 0.0, ..plain }, &scores, &[]), [0.0, 1.0, 0.0, 0.0])
    // At 0.5 the probabilities are squared: 1, 16, 4 and 9 of 30.
    near(counts(SampleOptions { temperature: 0.5, ..plain }, &scores, &[]), [0.033, 0.533, 0.133, 0.3])
    // Negative scores are multiplied: token 1's probability is squared, once.
    near(counts(SampleOptions { repeatPenalty: 2.0, ..plain }, &scores, &[1, 1, 9]), [0.132, 0.211, 0.263, 0.395])
}

// ---- A tiny model ---------------------------------------------------------

func tiny() -> Model {
    llm.openBlocking("./tests/data/tiny.gguf").unwrap()
}

func furthest(a: &[float32], b: &[float32]) -> float32 {
    assertEq(a.len(), b.len())
    var far: float32 = 0.0
    for i in 0..a.len() {
        // Not `max`, which would hide a NaN.
        let d = (a[i] - b[i]).abs()
        if !(d <= far) { far = d }
    }
    far
}

@test
func scoresMatchPyTorch() {
    let m = task.blockOn(llm.open("./tests/data/tiny.gguf")).unwrap()
    assertEq((m.architecture(), m.contextLen()), ("qwen3", 600))
    let all = m.newSession().unwrap().feedAllBlocking(&tinyIds).unwrap()
    // PyTorch's own float32 is 1e-5 from its float64 here, and the cache
    // stores float16.
    let exact = llm.openWithBlocking("./tests/data/tiny.gguf", &LoadOptions.new().withCacheEncoding(nn.Encoding.F32)).unwrap()
    let d = furthest(&exact.newSession().unwrap().feedAllBlocking(&tinyIds).unwrap()[..], &tinyScores)
    assert(d < 4e-5, "float32 cache: {d}")
    let d = furthest(&all[..], &tinyScores)
    assert(d < 2e-2, "float16 cache: {d}")

    let last = m.newSession().unwrap().feedBlocking(&tinyIds).unwrap()
    // One row is multiplied in another order than many.
    assert(furthest(&last[..], &all[all.len() - last.len()..]) < 1e-5)
}

@test
func pieceSizesDoNotMatter() {
    let m = tiny()
    // Longer than one step of reading.
    let ids: Vec<uint32> = (0..300u32).map(func(i) { i * 37 % 97 }).collect()
    let all = m.newSession().unwrap().feedAllBlocking(&ids[..]).unwrap()
    let last = &all[all.len() - 102..]
    for size in [300 as uint, 299, 90, 7] {
        var s = m.newSession().unwrap()
        var got: Vec<float32> = Vec.new()
        for part in ids.chunks(size) {
            got = s.feedBlocking(part).unwrap()
        }
        assertEq((s.ids().len(), s.remaining()), (300, 300))
        let d = furthest(&got[..], last)
        assert(d < 1e-4, "pieces of {size}: {d}")
    }
}

@test
func sessionsReuseWhatMatches() {
    let m = tiny()
    var s = m.newSession().unwrap()
    s.feedBlocking(&[5, 6, 7, 8]).unwrap()
    let want = m.newSession().unwrap().feedBlocking(&[5, 6, 9]).unwrap()
    let (got, reused) = s.replaceBlocking(&[5, 6, 9]).unwrap()
    assertEq((reused, s.ids().len()), (2, 3))
    assert(furthest(&got[..], &want[..]) < 1e-5)
    // The same again still needs the last token's scores.
    let (got, reused) = s.replaceBlocking(&[5, 6, 9]).unwrap()
    assertEq(reused, 2)
    assert(furthest(&got[..], &want[..]) < 1e-5)

    // Too much changes nothing.
    let long: Vec<uint32> = vec[1; 601]
    assert(s.replaceBlocking(&long[..]).isErr())
    assert(s.feedBlocking(&long[..598]).isErr())
    assertEq(s.ids(), &[5 as uint32, 6, 9][..])
}

func greedy() -> GenerateOptions {
    GenerateOptions.new().withTemperature(0.0).withMaxTokens(12)
}

@test
func conversationsKeepTheirPlace() {
    let m = tiny()
    var chat = m.newChat().unwrap().withSystem("old").withSystem("be brief")
    let first = chat.sendWithBlocking("hello", &greedy()).unwrap()
    assertEq((first.usage().reusedTokens, first.usage().outputTokens), (0, 12))
    assertEq(first.stopReason(), StopReason.MaxTokens)
    let second = chat.sendWithBlocking("more", &greedy()).unwrap()
    // The first prompt, at least, isn't read again.
    assert(second.usage().reusedTokens >= first.usage().promptTokens)
    let roles: Vec<Role> = chat.messages().iter().map(func(m) { m.role() }).collect()
    assertEq(roles, vec[Role.System, Role.User, Role.Assistant, Role.User, Role.Assistant])
    assertEq(chat.messages()[0].text(), "be brief")
    assertEq(chat.messages()[2].text(), first.text())

    // The same conversation without the cache says the same.
    var fresh = m.newChat().unwrap().withMessages(chat.messages()[..3].toVec())
    assertEq(fresh.sendWithBlocking("more", &greedy()).unwrap().text(), second.text())

    chat.clear()
    assertEq(chat.messages().len(), 1)
    assertEq(chat.sendWithBlocking("hello", &greedy()).unwrap().text(), first.text())
}

@test
func repliesEndWhereTheyShould() {
    let m = tiny()
    let full = m.generateWithBlocking("hello", &greedy()).unwrap()
    let stop = &full.text()[3..5]
    let r = m.generateWithBlocking("hello", &greedy().withStop(stop)).unwrap()
    assertEq(r.stopReason(), StopReason.StopSequence)
    assertEq(r.text(), &full.text()[..full.text().find(stop).unwrap()])

    // A context of 30 ends it, and the next message doesn't fit.
    let small = llm.openWithBlocking("./tests/data/tiny.gguf", &LoadOptions.new().withContextLen(30)).unwrap()
    var chat = small.newChat().unwrap()
    let r = chat.sendWithBlocking("hello", &greedy().withMaxTokens(100)).unwrap()
    assertEq(r.stopReason(), StopReason.ContextFull)
    match chat.sendBlocking("and then?") {
        Err(Error.ContextFull { needed, max }) => assert(needed > 30 && max == 30)
        _ => panic("it fit")
    }
    assertEq(chat.messages().len(), 2)
}

@test
func streamsCanStopEarly() {
    let m = tiny()
    var chat = m.newChat().unwrap()
    var text = String.new()
    {
        var stream = chat.sendStreamWithBlocking("hello", &greedy()).unwrap()
        for _ in 0..3 {
            if let Some(Event.Text(t)) = stream.nextBlocking().unwrap() {
                text.pushStr(t.asStr())
            }
        }
    }
    assert(!text.isEmpty())
    assertEq(&chat.messages()[1], &Message.assistant(text.asStr()))

    var stream = chat.sendStreamWithBlocking("hello", &greedy()).unwrap()
    var done: uint = 0
    while let Some(ev) = stream.nextBlocking().unwrap() {
        assertEq(done, 0)
        if let Event.Done(_, _) = ev { done += 1 }
    }
    assertEq(done, 1)
    assert(stream.nextBlocking().unwrap().isNone())
}

@test
func seedsRepeat() {
    let m = tiny()
    let say = func(seed: uint64) {
        let opts = GenerateOptions.new().withTemperature(3.0).withTopK(0).withTopP(1.0).withMaxTokens(16).withSeed(seed)
        String.from(m.generateWithBlocking("hello", &opts).unwrap().text())
    }
    assertEq(say(1), say(1))
    assert(say(1) != say(2))
}

@test
func promptsComeFromTheTemplate() {
    let m = tiny()
    let messages = [Message.system("s"), Message.user("u")]
    let want = "<|im_start|>system\ns<|im_end|>\n<|im_start|>user\nu<|im_end|>\n<|im_start|>assistant\n"
    assertEq(m.renderPrompt(&messages, ThinkingMode.Auto).unwrap().asStr(), want)
    let off = m.renderPrompt(&messages, ThinkingMode.Disabled).unwrap()
    assertEq(off.asStr(), format("{want}<think>\n\n</think>\n\n").asStr())
}

@test
func filesItCannotRunAreErrors() {
    let path = env.tempDir().join(format("llm_test_{}.gguf", process.id()).asStr())
    let open = func(w: WriterBuilder) {
        w.writeToFileBlocking(path.asStr()).unwrap()
        let r = llm.openBlocking(path.asStr())
        fs.removeFileBlocking(path.asStr()).unwrap()
        match r {
            Ok(_) => panic("it opened")
            Err(e) => e
        }
    }
    let vocab = func(arch: &string) {
        WriterBuilder.new().withString("general.architecture", arch).withString("tokenizer.ggml.model", "gpt2")
            .withArray("tokenizer.ggml.tokens", gguf.MetaArray.String(vec[String.from("a")]))
            .withArray("tokenizer.ggml.merges", gguf.MetaArray.String(Vec.new()))
    }
    match open(vocab("mamba")) {
        Error.UnsupportedArchitecture(a) => assertEq(a.asStr(), "mamba")
        e => panic("{e}")
    }
    match open(vocab("qwen3")) {
        Error.InvalidModel(_) => {}
        e => panic("{e}")
    }
    assert(llm.openBlocking("./nothing.gguf").isErr())
}
