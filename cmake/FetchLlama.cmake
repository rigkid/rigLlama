# Pin of the upstream llama.cpp release (ggml-org/llama.cpp).
# The pack never builds the engine from source (Pi / rebuild cost). An app that wants a local
# copy calls, after add_rigkit_application:
#
#   rigllama_deploy(example-yourApp)
#
# That downloads one SHA256-verified archive and copies it to <exeDir>/data/llama/runtime
# (host helper: cmake/RigKitRuntime.cmake). Option RIGLLAMA_BACKEND picks vulkan (any GPU),
# cpu, or auto (default): vulkan on Windows / Linux x86_64, cpu on Linux arm64 (Raspberry Pi 5,
# where a 1B-3B Q4 GGUF is the realistic size). macOS arm64 is one Metal build. CUDA builds are
# not pinned here (they need a separate cudart archive): unpack your own and set the pack's
# `executable` pref.

set(RIGLLAMA_RELEASE "b13042" CACHE STRING "Pinned llama.cpp release tag")
set(RIGLLAMA_BACKEND "auto" CACHE STRING "auto, vulkan or cpu")
set_property(CACHE RIGLLAMA_BACKEND PROPERTY STRINGS auto vulkan cpu)
option(RIGLLAMA_FETCH_RUNTIME "Download the pinned llama-server release when rigllama_deploy is used" ON)

set(RIGLLAMA_SHA_win_cpu_x64 "ca1ac52cbd28028a377774d413c62c3c7c84a85bed4e82436c54f5c93a183b25"
	CACHE INTERNAL "llama win cpu sha256")
set(RIGLLAMA_SHA_win_vulkan_x64 "bb8a4bcdecd8604094cfdb2724c9d0007a041e494e1e04c3a3d3da08f17d4c5b"
	CACHE INTERNAL "llama win vulkan sha256")
set(RIGLLAMA_SHA_ubuntu_cpu_x64 "1eaa3df9e3d090040487660e149910f73cadd24a3ec8cc80f95899e55441c536"
	CACHE INTERNAL "llama ubuntu cpu x64 sha256")
set(RIGLLAMA_SHA_ubuntu_vulkan_x64 "4a39b381aba8b9917f7c0046fd71ec36d201b79e1281b7ec9c2e10b42130d957"
	CACHE INTERNAL "llama ubuntu vulkan x64 sha256")
set(RIGLLAMA_SHA_ubuntu_cpu_arm64 "e0ea3d63587acaf670f9999ed3194474ebdb1f52325c1b2330befba28d576e31"
	CACHE INTERNAL "llama ubuntu cpu arm64 sha256")
set(RIGLLAMA_SHA_ubuntu_vulkan_arm64 "14c400972e8e649cbef6a6d689ca5085244a083a76002667fd51e0c1d0b2adbf"
	CACHE INTERNAL "llama ubuntu vulkan arm64 sha256")
set(RIGLLAMA_SHA_macos_arm64 "759df6ba811611789382edb8041e9a2b40a208801d43ab744b06259decb4a3cd"
	CACHE INTERNAL "llama macos arm64 sha256")

function(rigllama_deploy app_target)
	if(NOT TARGET ${app_target})
		message(WARNING "[rigLlama] rigllama_deploy: unknown target ${app_target}")
		return()
	endif()
	if(NOT RIGLLAMA_FETCH_RUNTIME)
		message(STATUS
			"[rigLlama] fetch OFF - place llama-server under <exeDir>/data/llama/runtime")
		return()
	endif()

	set(_proc "${CMAKE_HOST_SYSTEM_PROCESSOR}")
	if(_proc STREQUAL "")
		set(_proc "${CMAKE_SYSTEM_PROCESSOR}")
	endif()
	string(TOLOWER "${_proc}" _proc)

	set(_backend "${RIGLLAMA_BACKEND}")
	if(_backend STREQUAL "auto")
		if(_proc MATCHES "arm64|aarch64")
			set(_backend "cpu")
		else()
			set(_backend "vulkan")
		endif()
	endif()

	set(_tag "${RIGLLAMA_RELEASE}")
	set(_asset "")
	set(_sha "")
	set(_exe "llama-server")
	if(WIN32)
		set(_exe "llama-server.exe")
		if(_proc MATCHES "amd64|x86_64")
			set(_asset "llama-${_tag}-bin-win-${_backend}-x64.zip")
			set(_sha "${RIGLLAMA_SHA_win_${_backend}_x64}")
		endif()
	elseif(APPLE)
		if(_proc MATCHES "arm64|aarch64")
			set(_asset "llama-${_tag}-bin-macos-arm64.tar.gz")
			set(_sha "${RIGLLAMA_SHA_macos_arm64}")
		endif()
	elseif(UNIX)
		if(_proc MATCHES "x86_64|amd64")
			set(_arch "x64")
		elseif(_proc MATCHES "arm64|aarch64")
			set(_arch "arm64")
		endif()
		if(DEFINED _arch)
			if(_backend STREQUAL "vulkan")
				set(_asset "llama-${_tag}-bin-ubuntu-vulkan-${_arch}.tar.gz")
			else()
				set(_asset "llama-${_tag}-bin-ubuntu-${_arch}.tar.gz")
			endif()
			set(_sha "${RIGLLAMA_SHA_ubuntu_${_backend}_${_arch}}")
		endif()
	endif()

	if(_asset STREQUAL "" OR _sha STREQUAL "")
		message(WARNING
			"[rigLlama] no prebuilt llama-server for ${CMAKE_SYSTEM_NAME}/${CMAKE_SYSTEM_PROCESSOR} "
			"(${_backend}); build llama.cpp yourself and set the pack's `executable` pref")
		return()
	endif()

	if(DEFINED RIGKIT_ROOT AND NOT RIGKIT_ROOT STREQUAL "")
		set(_helper "${RIGKIT_ROOT}/cmake/RigKitRuntime.cmake")
	else()
		set(_helper "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../../../cmake/RigKitRuntime.cmake")
	endif()
	include("${_helper}")

	rigkit_deploy_runtime(${app_target}
		NAME rigLlama
		VERSION ${RIGLLAMA_RELEASE}
		URL "https://github.com/ggml-org/llama.cpp/releases/download/${RIGLLAMA_RELEASE}/${_asset}"
		SHA256 ${_sha}
		DEST llama/runtime
		EXECUTABLES ${_exe})
endfunction()
