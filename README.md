# rigLlama

Local LLM leaf: registers a **llama.cpp** backend (`llama`) on **rigLlm**. The engine is the pinned
prebuilt `llama-server` from [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp), run out of
process on a loopback port. This pack never compiles llama.cpp.

## Usage

1. Depend on **rigLlama** (pulls **rigLlm** and **rigAcp**).
2. Deploy the engine next to your exe from the app `CMakeLists.txt`:

```cmake
add_rigkit_application(SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
if(COMMAND rigllama_deploy)
	rigllama_deploy(example-yourApp)
endif()
```

3. Register after **rigLlm**: `packs->registerPack<rigkit::rigLlama>();`
4. Put a `.gguf` file in the shared model store, folder `llm/` (root: `RIGKIT_MODELS_DIR`, else
   `%LOCALAPPDATA%/RigKit/models`), or set **Models Folder** in Preferences.
5. Start it from **rigLlmUi** or `llm->backend("llama")->start("")`.

`RIGLLAMA_BACKEND` (CMake cache) picks `vulkan`, `cpu`, or `auto` (vulkan on Windows and Linux x86_64,
cpu on Linux arm64, Metal on macOS arm64). CUDA builds are not pinned: unpack your own and set the
**Executable** preference. `RIGLLAMA_FETCH_RUNTIME=OFF` skips the download.

## Preferences

`File > Preferences > rigLlama`

| Field | Purpose |
|-------|---------|
| Executable | Empty = `<exeDir>/data/llama/runtime/llama-server` |
| Models Folder | Empty = the shared `llm` lane |
| Model | Last model picked |
| Device | Id from `llama-server --list-devices` (`Vulkan1`, `CUDA0`) or `cpu`; empty = automatic |
| Port | 0 = claim a free loopback port per start |
| Context Tokens | Engine context (default 4096; 2048 on arm) |
| GPU Layers | Negative = offload every layer; 0 = CPU |
| Threads | 0 = engine default |

The status line reports the backend that is really computing (`vulkan`, `cpu`, ...) and the device,
not only what the prefs asked for. Structured output: `LlmRequest::jsonSchema` becomes a grammar in
llama-server, so a reply can be forced to a valid `rig.llm.model`.

## Pi / rebuild

**Pi risk.** The arm64 build is CPU only; a Pi 5 runs 1B-3B Q4 GGUF at a few tokens per second, and
the AI HAT+ 2 (Hailo-10H) does not accelerate GGUF. Defaults on arm are CPU, context 2048. Keep it off
lean show installs. **Rebuild risk:** none; the archive is downloaded and verified, never compiled.

## Example

`examples/example-llama`: a CLI that starts the engine, sends one prompt, and prints the reply with
the backend and device that actually ran. `--smoke` skips the live run (exit 0) when the engine or a
model is missing; `--rig-schema` also asks for a schema-constrained `rig.llm.model` and validates it.
Flags: `--model`, `--device`, `--prompt`, `--max-tokens`, `--help`.
