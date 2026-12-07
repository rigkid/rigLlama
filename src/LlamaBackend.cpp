#include "LlamaBackend.h"

#include "core/util/AppPaths.h"
#include "LlmHttp.h"
#include "LlmModels.h"
#include "ProcessStdio.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <spdlog/spdlog.h>

namespace rigkit {
namespace fs = std::filesystem;
namespace {

#if defined(_WIN32)
constexpr const char* kExeName = "llama-server.exe";
#else
constexpr const char* kExeName = "llama-server";
#endif

std::string trim(const std::string& s) {
	size_t a = 0;
	size_t b = s.size();
	while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) {
		++a;
	}
	while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) {
		--b;
	}
	return s.substr(a, b - a);
}

std::string lower(std::string s) {
	std::transform(s.begin(), s.end(), s.begin(),
				   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
	return s;
}

std::vector<std::string> splitLines(const std::string& text) {
	std::vector<std::string> lines;
	size_t pos = 0;
	while (pos <= text.size()) {
		const size_t nl = text.find('\n', pos);
		std::string line = text.substr(pos, nl == std::string::npos ? std::string::npos : nl - pos);
		if (!line.empty() && line.back() == '\r') {
			line.pop_back();
		}
		lines.push_back(std::move(line));
		if (nl == std::string::npos) {
			break;
		}
		pos = nl + 1;
	}
	return lines;
}

/// `Vulkan1` -> `vulkan`, `MTL0` -> `metal`, `CUDA0` -> `cuda`.
std::string backendKind(const std::string& deviceId) {
	size_t end = deviceId.size();
	while (end > 0 && std::isdigit(static_cast<unsigned char>(deviceId[end - 1]))) {
		--end;
	}
	const std::string kind = lower(deviceId.substr(0, end));
	if (kind == "mtl") {
		return "metal";
	}
	if (kind == "hip") {
		return "rocm";
	}
	return kind.empty() ? "gpu" : kind;
}

bool looksIntel(const std::string& name) {
	return lower(name).find("intel") != std::string::npos;
}

/// Parse `  Vulkan1: NVIDIA GeForce RTX 3060 Laptop GPU (6023 MiB, 5255 MiB free)`.
bool parseDeviceLine(const std::string& line, std::string& id, std::string& name) {
	const size_t colon = line.find(':');
	if (colon == std::string::npos || line.empty() ||
		!std::isspace(static_cast<unsigned char>(line[0]))) {
		return false;
	}
	id = trim(line.substr(0, colon));
	std::string rest = trim(line.substr(colon + 1));
	const size_t paren = rest.rfind(" (");
	if (paren != std::string::npos && rest.find("MiB", paren) != std::string::npos) {
		rest = trim(rest.substr(0, paren));
	}
	name = rest;
	return !id.empty() && !name.empty() && id.find(' ') == std::string::npos;
}

/// Number written just before @p unit in @p line (`12.5 tokens per second`), or -1.
double numberBefore(const std::string& line, const std::string& unit) {
	const size_t at = line.find(unit);
	if (at == std::string::npos) {
		return -1.0;
	}
	size_t end = at;
	while (end > 0 && line[end - 1] == ' ') {
		--end;
	}
	size_t begin = end;
	while (begin > 0 &&
		   (std::isdigit(static_cast<unsigned char>(line[begin - 1])) || line[begin - 1] == '.')) {
		--begin;
	}
	if (begin == end) {
		return -1.0;
	}
	return std::strtod(line.substr(begin, end - begin).c_str(), nullptr);
}

} // namespace

LlamaBackend::LlamaBackend(LlamaPrefs& prefs) : m_prefs(prefs) {
	refresh();
}

LlamaBackend::~LlamaBackend() {
	m_stop = true;
	if (m_probe.joinable()) {
		m_probe.join();
	}
	stop();
}

void LlamaBackend::refresh() {
	m_stop = true;
	if (m_probe.joinable()) {
		m_probe.join();
	}
	m_stop = false;

	Library lib;
	if (!m_prefs.executable.empty()) {
		if (fs::exists(m_prefs.executable)) {
			lib.executable = m_prefs.executable;
		}
	} else {
		const fs::path deployed = fs::path(AppPaths::getDataDir()) / "llama" / "runtime" / kExeName;
		if (fs::exists(deployed)) {
			lib.executable = deployed.string();
		}
	}
	lib.modelsDir =
		m_prefs.modelsDir.empty() ? AppPaths::getSharedModelsDir("llm") : m_prefs.modelsDir;
	lib.models = llmScanModels(lib.modelsDir, {".gguf"});
	lib.probing = !lib.executable.empty();

	const std::string exe = lib.executable;
	{
		std::lock_guard<std::mutex> lock(m_mu);
		m_lib = std::move(lib);
	}
	if (!exe.empty()) {
		m_probe = std::thread([this, exe]() { probeDevices(exe); });
	}
}

void LlamaBackend::probeDevices(std::string exe) {
	const std::string cwd = fs::path(exe).parent_path().string();
	const ProcessRunResult run = runProcess(exe, {"--list-devices"}, cwd, 30000, &m_stop);
	if (m_stop) {
		return;
	}

	std::vector<Device> devices;
	bool inList = false;
	for (const std::string& line : splitLines(run.output)) {
		if (line.find("Available devices") != std::string::npos) {
			inList = true;
			continue;
		}
		Device d;
		if (inList && parseDeviceLine(line, d.id, d.name)) {
			devices.push_back(std::move(d));
		}
	}

	std::string error;
	if (!run.started) {
		error = "could not start llama-server";
	} else if (run.timedOut) {
		error = "llama-server --list-devices timed out";
	}

	std::lock_guard<std::mutex> lock(m_mu);
	m_lib.devices = std::move(devices);
	m_lib.probeError = std::move(error);
	m_lib.probing = false;
	spdlog::info("[rigLlama] {} device(s){}", m_lib.devices.size(),
				 m_lib.probeError.empty() ? "" : " - " + m_lib.probeError);
}

LlmBackendStatus LlamaBackend::status() const {
	Library lib;
	Run run;
	{
		std::lock_guard<std::mutex> lock(m_mu);
		lib = m_lib;
		run = m_run;
	}

	LlmBackendStatus s;
	s.backendId = id();
	s.label = "llama.cpp (local)";
	s.requestedBackend = run.requestedDevice.empty() ? "auto" : run.requestedDevice;
	s.running = run.running;
	s.ready = run.ready;
	s.loadedModel = run.model;
	s.lastTokPerSec = run.tokPerSec;
	s.actualBackend = "unavailable";

	if (lib.executable.empty()) {
		s.detail = "llama-server not found (build with rigllama_deploy or set Executable)";
		return s;
	}
	if (lib.probing) {
		s.pending = true;
		s.detail = "Listing devices...";
		return s;
	}
	if (!lib.probeError.empty()) {
		s.detail = lib.probeError;
		return s;
	}
	if (lib.models.empty()) {
		s.detail = "No .gguf models in " + lib.modelsDir;
		return s;
	}

	s.available = true;
	if (run.running || !run.detail.empty()) {
		s.actualBackend = run.actualBackend.empty() ? "unavailable" : run.actualBackend;
		s.actualDevice = run.actualDevice;
		s.pending = run.running && !run.ready;
		s.detail = run.detail;
	} else {
		s.detail = "Ready to start";
	}
	return s;
}

std::vector<std::string> LlamaBackend::modelChoices() const {
	std::lock_guard<std::mutex> lock(m_mu);
	std::vector<std::string> out;
	std::error_code ec;
	for (const std::string& path : m_lib.models) {
		fs::path rel = fs::relative(path, m_lib.modelsDir, ec);
		if (ec || rel.empty() || *rel.begin() == "..") {
			out.push_back(path);
		} else {
			out.push_back(rel.generic_string());
		}
	}
	return out;
}

std::string LlamaBackend::resolveModel(const Library& lib, const std::string& requested,
									   std::string& why) const {
	std::string want = requested.empty() ? m_prefs.model : requested;
	if (want.empty()) {
		if (lib.models.empty()) {
			why = "No .gguf models in " + lib.modelsDir;
			return {};
		}
		return lib.models.front();
	}
	std::error_code ec;
	for (const std::string& path : lib.models) {
		const fs::path p(path);
		const fs::path rel = fs::relative(p, lib.modelsDir, ec);
		if (path == want || p.filename().string() == want ||
			(!ec && rel.generic_string() == want)) {
			return path;
		}
	}
	const fs::path direct(want);
	if (direct.is_absolute() && fs::is_regular_file(direct, ec)) {
		return direct.string();
	}
	why = "Model '" + want + "' not found in " + lib.modelsDir;
	return {};
}

bool LlamaBackend::pickDevice(const Library& lib, Device& out, bool& cpuOnly,
							  std::string& why) const {
	cpuOnly = false;
	const std::string want = lower(m_prefs.device);
	if (want == "cpu" || want == "none") {
		cpuOnly = true;
		return true;
	}
	if (!want.empty()) {
		for (const Device& d : lib.devices) {
			if (lower(d.id) == want) {
				out = d;
				return true;
			}
		}
		std::string have;
		for (const Device& d : lib.devices) {
			have += (have.empty() ? "" : ", ") + d.id;
		}
		why = "Device '" + m_prefs.device + "' not found (have: " + (have.empty() ? "none" : have) +
			  ")";
		return false;
	}
	for (const Device& d : lib.devices) {
		if (!looksIntel(d.name)) {
			out = d;
			return true;
		}
	}
	if (!lib.devices.empty()) {
		out = lib.devices.front();
		return true;
	}
	cpuOnly = true;
	return true;
}

void LlamaBackend::joinWatcher() {
	m_watchStop = true;
	if (m_watcher.joinable()) {
		m_watcher.join();
	}
}

bool LlamaBackend::start(const std::string& model) {
	Library lib;
	{
		std::lock_guard<std::mutex> lock(m_mu);
		lib = m_lib;
	}
	auto fail = [this](const std::string& why) {
		std::lock_guard<std::mutex> lock(m_mu);
		m_run = Run{};
		m_run.detail = why;
		return false;
	};

	if (lib.executable.empty()) {
		return fail("llama-server not found");
	}
	if (lib.probing) {
		return fail("Still listing devices - try again in a moment");
	}
	std::string why;
	const std::string modelPath = resolveModel(lib, model, why);
	if (modelPath.empty()) {
		return fail(why);
	}
	Device device;
	bool cpuOnly = false;
	if (!pickDevice(lib, device, cpuOnly, why)) {
		return fail(why);
	}

	stop();

	std::uint16_t port = static_cast<std::uint16_t>(m_prefs.port > 0 ? m_prefs.port : 0);
	if (port == 0) {
		port = llmClaimFreePort();
	}
	if (port == 0) {
		return fail("No free loopback port");
	}

	std::vector<std::string> args = {
		"-m",	   modelPath,
		"--host",  "127.0.0.1",
		"--port",  std::to_string(port),
		"-c",	   std::to_string(std::max(256, m_prefs.contextTokens)),
		"--jinja", "--no-webui"};
	if (cpuOnly) {
		args.insert(args.end(), {"--device", "none", "-ngl", "0"});
	} else {
		args.insert(args.end(), {"--device", device.id, "-ngl",
								 std::to_string(m_prefs.gpuLayers < 0 ? 999 : m_prefs.gpuLayers)});
	}
	if (m_prefs.threads > 0) {
		args.insert(args.end(), {"-t", std::to_string(m_prefs.threads)});
	}

	auto proc = std::make_unique<ProcessStdio>();
	if (!proc->start(lib.executable, args, fs::path(lib.executable).parent_path().string())) {
		return fail("Could not start llama-server");
	}
	m_proc = std::move(proc);

	const std::string served = fs::path(modelPath).filename().string();
	{
		std::lock_guard<std::mutex> lock(m_mu);
		m_run = Run{};
		m_run.running = true;
		m_run.port = port;
		m_run.model = served;
		m_run.requestedDevice = cpuOnly ? "cpu" : backendKind(device.id);
		m_run.detail = "Loading " + served + "...";
	}
	if (!model.empty()) {
		m_prefs.model = model;
	}
	spdlog::info("[rigLlama] start {} on 127.0.0.1:{} device={}", served, port,
				 cpuOnly ? std::string("cpu") : device.id);

	m_watchStop = false;
	m_watcher = std::thread([this, port, device, cpuOnly]() { watch(port, device, cpuOnly); });
	return true;
}

void LlamaBackend::noteLogLine(const std::string& line, const Device& device, bool cpuOnly) {
	std::lock_guard<std::mutex> lock(m_mu);
	const size_t off = line.find("offloaded ");
	if (off != std::string::npos && line.find("layers to GPU") != std::string::npos) {
		const long n = std::strtol(line.c_str() + off + 10, nullptr, 10);
		m_run.offloadSeen = true;
		if (n > 0 && !cpuOnly) {
			m_run.actualBackend = backendKind(device.id);
			m_run.actualDevice = device.name;
		} else {
			m_run.actualBackend = "cpu";
			m_run.actualDevice = "CPU";
		}
		return;
	}
	if (line.find("eval time") != std::string::npos &&
		line.find("prompt eval") == std::string::npos) {
		const double tps = numberBefore(line, " tokens per second");
		if (tps > 0.0) {
			m_run.tokPerSec = tps;
		}
	}
}

void LlamaBackend::watch(std::uint16_t port, Device device, bool cpuOnly) {
	std::string pending;
	std::string lastProblem;
	auto feed = [&](const std::string& chunk) {
		pending += chunk;
		size_t nl;
		while ((nl = pending.find('\n')) != std::string::npos) {
			std::string line = pending.substr(0, nl);
			pending.erase(0, nl + 1);
			if (!line.empty() && line.back() == '\r') {
				line.pop_back();
			}
			noteLogLine(line, device, cpuOnly);
			const std::string low = lower(line);
			if (low.find("error") != std::string::npos || low.find("failed") != std::string::npos) {
				lastProblem = trim(line);
			}
		}
	};

	auto lastHealth = std::chrono::steady_clock::now() - std::chrono::seconds(1);
	bool ready = false;
	while (!m_watchStop) {
		std::string chunk;
		m_proc->readAvailable(chunk);
		feed(chunk);

		if (!m_proc->running()) {
			std::string tail;
			m_proc->readAvailable(tail);
			feed(tail);
			std::lock_guard<std::mutex> lock(m_mu);
			m_run.running = false;
			m_run.ready = false;
			m_run.detail =
				lastProblem.empty() ? "llama-server exited" : "llama-server exited: " + lastProblem;
			spdlog::warn("[rigLlama] {}", m_run.detail);
			return;
		}

		if (!ready &&
			std::chrono::steady_clock::now() - lastHealth > std::chrono::milliseconds(300)) {
			lastHealth = std::chrono::steady_clock::now();
			LlmHttpRequest req;
			req.port = port;
			req.path = "/health";
			req.timeoutMs = 500;
			req.cancel = &m_watchStop;
			if (llmHttp(req).status == 200) {
				ready = true;
				std::lock_guard<std::mutex> lock(m_mu);
				m_run.ready = true;
				if (!m_run.offloadSeen) {
					m_run.actualBackend = cpuOnly ? "cpu" : backendKind(device.id);
					m_run.actualDevice = cpuOnly ? "CPU" : device.name;
				}
				m_run.detail = "Ready (" + m_run.actualBackend + ", " + m_run.actualDevice + ")";
				spdlog::info("[rigLlama] {}", m_run.detail);
			}
		}
		std::this_thread::sleep_for(std::chrono::milliseconds(40));
	}
}

void LlamaBackend::stop() {
	joinWatcher();
	if (m_proc) {
		m_proc->stop();
		m_proc.reset();
	}
	std::lock_guard<std::mutex> lock(m_mu);
	if (m_run.running || m_run.ready) {
		m_run.running = false;
		m_run.ready = false;
		m_run.detail = "Stopped";
	}
}

bool LlamaBackend::endpoint(LlmEndpoint& out) const {
	std::lock_guard<std::mutex> lock(m_mu);
	if (!m_run.ready || m_run.port == 0) {
		return false;
	}
	out.host = "127.0.0.1";
	out.port = m_run.port;
	out.model = m_run.model;
	return true;
}

} // namespace rigkit
