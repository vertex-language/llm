// Lists the models with short names.
//
//     vertex run ./examples/models
package main

import "llm"

func main() {
    for m in llm.models() {
        for f in m.files {
            println("{}@{}  {} MB  https://huggingface.co/{}", m.name, f.quant, f.bytes / 1_000_000, m.repo)
        }
    }
}
