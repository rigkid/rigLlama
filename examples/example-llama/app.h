#pragma once

#include "core/U_core.h"

#include <memory>
#include <string>

namespace rigkit {
class rigLlm;
class rigLlama;
} // namespace rigkit

class LlamaApp : public rigkit::IApp {
  public:
	void parseCommandLineArgs(const rigkit::CommandLineArgs& args) override;
	void setup() override;
	void update(float) override {}

	bool failed() const { return m_failed; }

  private:
	bool runSmokeOrCli();
	bool runPrompt();
	bool runRigSchema();

	std::shared_ptr<rigkit::rigLlm> m_llm;
	std::shared_ptr<rigkit::rigLlama> m_llama;
	bool m_smoke = false;
	bool m_rigSchema = false;
	bool m_failed = false;
	std::string m_prompt = "In one sentence, what is an entity component system?";
	std::string m_model;
	std::string m_device;
	int m_maxTokens = 128;
};
