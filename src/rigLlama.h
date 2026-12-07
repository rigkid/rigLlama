#pragma once

#include "core/pack/IPack.h"
#include "LlamaPrefs.h"

namespace rigkit {

/**
 * @brief Local LLM leaf: registers a llama.cpp (`llama-server`) backend on **rigLlm**.
 * @details No ImGui. The engine is a pinned prebuilt release deployed next to the app by
 * `rigllama_deploy(<target>)` (see `cmake/FetchLlama.cmake`) and run out of process. Models are
 * the `.gguf` files of the shared `llm` folder. Does not start a server by itself; a panel or app
 * calls `rigLlm::activeBackend()->start(model)`.
 */
class rigLlama : public IPack {
  public:
	rigLlama();

	void setup() override;
	void cleanup() override;

	/** @brief Re-scan models and devices (after dropping a model into the folder). */
	void refresh();

	LlamaPrefs& prefs() { return m_prefs; }

  private:
	LlamaPrefs m_prefs;
};

} // namespace rigkit
