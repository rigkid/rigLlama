#include "rigLlama.h"

#include "core/RigKitEngine.h"
#include "core/pack/PackRegistry.h"
#include "core/util/MSettings.h"
#include "LlamaBackend.h"
#include "rigLlm.h"

#include <spdlog/spdlog.h>

namespace rigkit {

rigLlama::rigLlama() : IPack("rigLlama") {
#if defined(__aarch64__) || defined(__arm__) || defined(_M_ARM64) || defined(_M_ARM)
	// Pi floor: CPU build, small context. Hailo does not accelerate GGUF.
	m_prefs.device = "cpu";
	m_prefs.gpuLayers = 0;
	m_prefs.contextTokens = 2048;
#endif
}

void rigLlama::setup() {
	auto* llm = getPack<rigLlm>("rigLlm");
	if (!llm) {
		spdlog::error("[rigLlama] rigLlm is not loaded; backend not registered");
		return;
	}
	if (auto* engine = getEngine()) {
		if (auto* settings = engine->getSettingsManager()) {
			settings->registerPreferences(
				"rigLlama.prefs", "rigLlama", &m_prefs, [this]() { refresh(); }, "AI");
			settings->clearDirty();
		}
	}
	// Prefs are loaded by now, so the first scan sees the saved model folder.
	llm->addBackend(std::make_shared<LlamaBackend>(m_prefs));
	spdlog::info("[rigLlama] setup - backend registered");
}

void rigLlama::cleanup() {
	if (auto* engine = getEngine()) {
		if (auto* settings = engine->getSettingsManager()) {
			settings->unregisterPreferences("rigLlama.prefs");
		}
	}
}

void rigLlama::refresh() {
	auto* llm = getPack<rigLlm>("rigLlm");
	if (!llm) {
		return;
	}
	if (auto* backend = dynamic_cast<LlamaBackend*>(llm->backend("llama"))) {
		backend->refresh();
	}
}

} // namespace rigkit

namespace {
struct rigLlamaRegistrar {
	rigLlamaRegistrar() {
		rigkit::PackRegistry::instance().addFactory("rigLlama", []() {
			return std::shared_ptr<rigkit::IPack>(std::make_shared<rigkit::rigLlama>());
		});
	}
};
static rigLlamaRegistrar rigLlama_auto_reg;
} // namespace
