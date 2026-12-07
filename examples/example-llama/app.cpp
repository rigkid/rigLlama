#include "app.h"

#include "rendering/U_gladGlfw.h"
#include "core/RigKitEngine.h"
#include "core/pack/MPack.h"
#include "core/util/CommandLineArgs.h"
#include "LlmClient.h"
#include "LlmCodecs.h"
#include "rigLlama.h"
#include "rigLlm.h"
#include "rigLlmComponent.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <spdlog/spdlog.h>
#include <thread>

void LlamaApp::parseCommandLineArgs(const rigkit::CommandLineArgs& args) {
	IApp::parseCommandLineArgs(args);
	if (args.hasFlag("smoke") || args.hasFlag("smoke-llama")) {
		m_smoke = true;
	}
	if (args.hasFlag("rig-schema")) {
		m_rigSchema = true;
	}
	if (const auto p = args.getValue("prompt")) {
		m_prompt = *p;
	}
	if (const auto m = args.getValue("model")) {
		m_model = *m;
	}
	if (const auto d = args.getValue("device")) {
		m_device = *d;
	}
	if (const auto t = args.getValue("max-tokens")) {
		m_maxTokens = std::max(8, std::atoi(t->c_str()));
	}
	if (args.hasFlag("help") || args.hasFlag("h")) {
		std::cout << "example-llama - rigLlama CLI / smoke\n\n"
				  << "  --smoke              Skip the live run when the engine or a model is "
					 "missing (exit 0)\n"
				  << "  --prompt <text>      Prompt for the plain run\n"
				  << "  --model <file>       GGUF (absolute, or relative to the models folder)\n"
				  << "  --device <id>        Device id from `llama-server --list-devices`, or cpu\n"
				  << "  --max-tokens <n>     Reply cap (default 128)\n"
				  << "  --rig-schema         Also ask for a rig.llm.model value under a JSON "
					 "schema grammar\n"
				  << "  --help\n\n"
				  << "Models: put .gguf files in the shared llm folder\n"
				  << "(RIGKIT_MODELS_DIR/llm, else the per-user RigKit models folder).\n";
		std::exit(0);
	}
}

bool LlamaApp::runPrompt() {
	rigkit::LlmEndpoint endpoint;
	if (!m_llm->activeBackend() || !m_llm->activeBackend()->endpoint(endpoint)) {
		spdlog::error("example-llama: no endpoint");
		return false;
	}
	rigkit::LlmRequest req;
	req.messages = {{"user", m_prompt, {}, {}}};
	req.maxTokens = m_maxTokens;
	req.temperature = 0.2f;
	std::string streamed;
	const rigkit::LlmReply reply = rigkit::llmComplete(
		endpoint, req, nullptr,
		[&](const std::string& content, const std::string&) { streamed += content; });
	if (!reply.ok) {
		spdlog::error("example-llama: {}", reply.error);
		return false;
	}
	spdlog::info("example-llama: reply ({} tokens, {:.1f} tok/s): {}", reply.completionTokens,
				 reply.tokPerSec, reply.content);
	return !streamed.empty() && streamed == reply.content;
}

bool LlamaApp::runRigSchema() {
	rigkit::LlmEndpoint endpoint;
	if (!m_llm->activeBackend() || !m_llm->activeBackend()->endpoint(endpoint)) {
		spdlog::error("example-llama: no endpoint");
		return false;
	}
	rigkit::LlmRequest req;
	req.messages = {
		{"system", "Answer with one JSON object that describes a model. No other text.", {}, {}},
		{"user",
		 "Describe a small chat model for a Raspberry Pi 5 that runs on the CPU with a 2048 "
		 "token context window and answers up to 256 tokens.",
		 {},
		 {}}};
	req.jsonSchema = rigkit::llmModelSchema().dump();
	req.maxTokens = 200;
	req.temperature = 0.2f;
	req.stream = false;
	const rigkit::LlmReply reply = rigkit::llmComplete(endpoint, req);
	if (!reply.ok) {
		spdlog::error("example-llama --rig-schema: {}", reply.error);
		return false;
	}
	rigkit::json parsed;
	try {
		parsed = rigkit::json::parse(reply.content);
	} catch (const std::exception& e) {
		spdlog::error("example-llama --rig-schema: not JSON ({}): {}", e.what(), reply.content);
		return false;
	}
	rigkit::ecs::CLlmModel model;
	if (!rigkit::llmModelFromJson(parsed, model)) {
		spdlog::error("example-llama --rig-schema: not a rig.llm.model: {}", reply.content);
		return false;
	}
	spdlog::info("example-llama --rig-schema: rig.llm.model {}",
				 rigkit::llmModelToJson(model).dump());
	return true;
}

bool LlamaApp::runSmokeOrCli() {
	if (!m_llm || !m_llama) {
		spdlog::error("example-llama: missing packs");
		return false;
	}
	if (!m_device.empty()) {
		m_llama->prefs().device = m_device;
	}
	m_llama->refresh();

	rigkit::ILlmBackend* backend = m_llm->backend("llama");
	if (!backend) {
		spdlog::error("example-llama: backend not registered");
		return false;
	}

	// Device listing runs in the background; wait for the answer.
	rigkit::LlmBackendStatus status = backend->status();
	for (int i = 0; i < 600 && status.pending; ++i) {
		std::this_thread::sleep_for(std::chrono::milliseconds(50));
		status = backend->status();
	}
	spdlog::info("example-llama: available={} detail='{}' models={}", status.available,
				 status.detail, backend->modelChoices().size());
	if (!status.available) {
		if (m_smoke) {
			spdlog::info("example-llama --smoke: backend unavailable ({}) - skip (ok)",
						 status.detail);
			return true;
		}
		spdlog::error("example-llama: backend unavailable ({}); pass --smoke to skip",
					  status.detail);
		return false;
	}

	if (!backend->start(m_model)) {
		spdlog::error("example-llama: start failed ({})", backend->status().detail);
		return false;
	}
	for (int i = 0; i < 6000; ++i) {
		status = backend->status();
		if (status.ready || !status.running) {
			break;
		}
		std::this_thread::sleep_for(std::chrono::milliseconds(100));
	}
	if (!status.ready) {
		spdlog::error("example-llama: server did not become ready ({})", status.detail);
		backend->stop();
		return false;
	}
	spdlog::info("example-llama: {} on {} ({}), model {}", status.label, status.actualBackend,
				 status.actualDevice, status.loadedModel);

	bool ok = runPrompt();
	if (ok && m_rigSchema) {
		ok = runRigSchema();
	}
	backend->stop();
	return ok;
}

void LlamaApp::setup() {
	spdlog::info("example-llama");
	auto* packs = m_engine->getPackManager();
	if (!packs) {
		m_failed = true;
		return;
	}
	packs->registerPack<rigkit::rigLlmComponent>();
	packs->registerPack<rigkit::rigLlm>();
	packs->registerPack<rigkit::rigLlama>();
	packs->initAll();
	packs->setupAll();
	m_llm = packs->getPack<rigkit::rigLlm>();
	m_llama = packs->getPack<rigkit::rigLlama>();

	m_failed = !runSmokeOrCli();
	if (auto* win = m_engine->getWindow()) {
		glfwSetWindowShouldClose(win, GLFW_TRUE);
	}
}
