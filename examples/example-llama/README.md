# example-llama

CLI teaching app for **rigLlama**: deploys the pinned `llama-server` next to the exe, starts it on a
model from the shared `llm` folder, sends one prompt, and prints the reply with the backend and
device that actually ran.

```bash
cmake -S packs/rigLlama/examples/example-llama -B packs/rigLlama/examples/example-llama/build
cmake --build packs/rigLlama/examples/example-llama/build --target example-llama
example-llama --prompt "Say hello" --max-tokens 64
```

`--smoke` skips the live run (exit 0) when the engine or a model is missing. `--rig-schema` also asks
for a `rig.llm.model` under a JSON-schema grammar and validates it. Also: `--model`, `--device`,
`--help`.
