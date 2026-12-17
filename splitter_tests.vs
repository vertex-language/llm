package llm

import { VecDeque } from "collections"

/// What comes out of a splitter for `parts`, as "T:" reasoning and "A:" answer
/// pieces, and whether it reached a stop text. 1 opens reasoning, 2 closes it.
@cfg(test)
func split(prompt: &[uint32], stop: &[&string], parts: &[Piece]) -> (string, bool) {
    let stop: Vec<string> = stop.iter().map(func(s) { String.from(*s) }).collect()
    var sp = Splitter.new(Some((1, 2)), prompt, &stop[..])
    var out: VecDeque<Event> = VecDeque.new()
    var stopped = false
    for p in parts {
        match p {
            Piece.Tag(id) => sp.tag(*id, &mut out)
            Piece.Text(t) => {
                if sp.push(*t, &mut out) {
                    stopped = true
                    break
                }
            }
        }
    }
    if !stopped {
        sp.flush(&mut out)
    }
    var s = String.new()
    for ev in &out {
        match ev {
            Event.Thinking(t) => s.pushStr(format("T:{t}|").asStr())
            Event.Text(t) => s.pushStr(format("A:{t}|").asStr())
            Event.Done(_, _) => {}
        }
    }
    (s, stopped)
}

@cfg(test)
enum Piece { Tag(uint32); Text(&static string) }

@cfg(test)
@test
func reasoningIsSeparateFromTheAnswer() {
    let parts = [Piece.Tag(1), Piece.Text("\n"), Piece.Text("hm"), Piece.Text("\n"), Piece.Tag(2), Piece.Text("\n\n"), Piece.Text("\nYes"), Piece.Text(" \n")]
    let (s, _) = split(&[], &[], &parts)
    assertEq(s.asStr(), "T:hm|T:\n|A:Yes|A: \n|")
    // A template that opens or closes the reasoning itself.
    let parts = [Piece.Text("a"), Piece.Tag(2), Piece.Text("b")]
    assertEq(split(&[1], &[], &parts).0.asStr(), "T:a|A:b|")
    assertEq(split(&[1, 5, 2, 6], &[], &[Piece.Text("b")]).0.asStr(), "A:b|")
}

@cfg(test)
@test
func stopTextsAreFoundAcrossPieces() {
    let parts = [Piece.Text("one E"), Piece.Text("N"), Piece.Text("D two")]
    assertEq(split(&[], &["END"], &parts), (String.from("A:one |"), true))
    // Text that only looked like the start of one still comes out.
    let parts = [Piece.Text("xEN"), Piece.Text("EN"), Piece.Text("!")]
    assertEq(split(&[], &["END"], &parts), (String.from("A:x|A:EN|A:EN!|"), false))
    assertEq(split(&[], &["END"], &[Piece.Text("E")]), (String.from("A:E|"), false))
    // The earliest wins, whichever was listed first.
    assertEq(split(&[], &["c", "b"], &[Piece.Text("abc")]), (String.from("A:a|"), true))
    // Characters of more than one byte, split from a lookalike.
    assertEq(split(&[], &["\u{e9}!"], &[Piece.Text("caf\u{e9}"), Piece.Text("?\u{e8}")]), (String.from("A:caf|A:\u{e9}?\u{e8}|"), false))
    // Reasoning can mention it.
    let parts = [Piece.Tag(1), Piece.Text("END"), Piece.Tag(2), Piece.Text("ok")]
    assertEq(split(&[], &["END"], &parts), (String.from("T:END|A:ok|"), false))
}
