#pragma once

#include <atomic>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "ILlmBackend.h"
#include "LlamaPrefs.h"

namespace rigkit {

class ProcessStdio;

/**
 * @brief Local LLM through a prebuilt `llama-server` (llama.cpp), run out of process.
 * @details Usage: `rigLlama::setup()` registers one on **rigLlm**. At construction and refresh()
 * it finds the executable, lists the `.gguf` files of the shared `llm` folder, and asks
 * `llama-server --list-devices` on a background thread; until that answers status() is not
 * available and says why. start(model) spawns one server bound to 127.0.0.1 and a watcher thread
 * waits for `/health`; a crash or VRAM exhaustion ends only that server, never the Draw loop.
 * `actualBackend` / `actualDevice` come from what the server reports it offloaded to, not from
 * the preference (automatic device = first discrete GPU, else first GPU, else CPU). Does not
 * download models and does not edit the user's files. Pi: CPU build only, 1B-3B Q4 GGUFs.
 */
class LlamaBackend : public ILlmBackend {
  public:
	explicit LlamaBackend(LlamaPrefs& prefs);
	~LlamaBackend() override;

	/** @brief Re-find the executable and models, re-list devices (async). Main thread. */
	void refresh();

	std::string id() const override { return "llama"; }
	LlmBackendStatus status() const override;
	std::vector<std::string> modelChoices() const override;
	bool start(const std::string& model) override;
	void stop() override;
	bool endpoint(LlmEndpoint& out) const override;

  private:
	struct Device {
		std::string id;	  ///< As printed by `--list-devices` (`Vulkan1`, `CUDA0`).
		std::string name; ///< Marketing name.
	};

	/// Library state refreshed off the UI thread. Guarded by m_mu.
	struct Library {
		std::string executable;
		std::string modelsDir;
		std::vector<std::string> models; ///< Absolute paths, sorted.
		std::vector<Device> devices;
		bool probing = false;
		std::string probeError;
	};

	/// What the running (or last) server is doing. Guarded by m_mu.
	struct Run {
		bool running = false;
		bool ready = false;
		std::uint16_t port = 0;
		std::string model; ///< File name served.
		std::string requestedDevice;
		std::string actualBackend;
		std::string actualDevice;
		std::string detail;
		double tokPerSec = 0.0;
		bool offloadSeen = false;
	};

	void probeDevices(std::string exe);
	void watch(std::uint16_t port, Device device, bool cpuOnly);
	void noteLogLine(const std::string& line, const Device& device, bool cpuOnly);
	bool pickDevice(const Library& lib, Device& out, bool& cpuOnly, std::string& why) const;
	std::string resolveModel(const Library& lib, const std::string& requested,
							 std::string& why) const;
	void joinWatcher();

	LlamaPrefs& m_prefs;
	mutable std::mutex m_mu;
	Library m_lib;
	Run m_run;
	std::thread m_probe;
	std::thread m_watcher;
	std::unique_ptr<ProcessStdio> m_proc;
	std::atomic<bool> m_stop{false};
	std::atomic<bool> m_watchStop{false};
};

} // namespace rigkit
