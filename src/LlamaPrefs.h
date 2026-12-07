#pragma once

#include <string>
#include <vector>

#include "ecs/PropertyReflection.h"

namespace rigkit {

/**
 * @brief Preferences for **rigLlama** (File > Preferences).
 * @details Empty strings mean the default: the deployed `data/llama/runtime/llama-server`, the
 * shared `llm` model folder, the last chosen model, an automatic device. `device` is an id from
 * `llama-server --list-devices` (`Vulkan1`, `CUDA0`) or `cpu` to force the CPU. `gpuLayers` < 0
 * offloads every layer. `port` 0 picks a free loopback port per start.
 */
struct LlamaPrefs {
	std::string executable;
	std::string modelsDir;
	std::string model;
	std::string device;
	int port = 0;
	int contextTokens = 4096;
	int gpuLayers = -1;
	int threads = 0;

	std::vector<sProp> GetProperties() {
		return {
			{0, "Executable", EPT_STRING, &executable},
			{1, "Models Folder", EPT_STRING, &modelsDir},
			{2, "Model", EPT_STRING, &model},
			{3, "Device", EPT_STRING, &device},
			{4, "Port", EPT_INT, &port},
			{5, "Context Tokens", EPT_INT, &contextTokens},
			{6, "GPU Layers", EPT_INT, &gpuLayers},
			{7, "Threads", EPT_INT, &threads},
		};
	}
};

} // namespace rigkit
