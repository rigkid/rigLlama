file(READ "${CMAKE_CURRENT_LIST_DIR}/pack.json" PACK_JSON)
string(JSON PACK_NAME GET "${PACK_JSON}" name)

foreach(_dep IN ITEMS rigLlm rigAcp)
	if(NOT TARGET ${_dep})
		if(DEFINED RIGKIT_ROOT AND NOT RIGKIT_ROOT STREQUAL "")
			set(_dep_dir "${RIGKIT_ROOT}/packs/${_dep}")
		else()
			set(_dep_dir "${CMAKE_SOURCE_DIR}/packs/${_dep}")
		endif()
		if(EXISTS "${_dep_dir}/CMakeLists.txt")
			add_subdirectory("${_dep_dir}" "${CMAKE_BINARY_DIR}/packs/${_dep}")
		else()
			message(FATAL_ERROR "${PACK_NAME} requires ${_dep} under packs/${_dep}")
		endif()
	endif()
endforeach()

include("${CMAKE_CURRENT_LIST_DIR}/cmake/FetchLlama.cmake")

add_library(${PACK_NAME} STATIC
	src/rigLlama.cpp
	src/rigLlama.h
	src/LlamaPrefs.h
	src/LlamaBackend.cpp
	src/LlamaBackend.h
)
target_link_libraries(${PACK_NAME} PUBLIC rigkit rigLlm rigAcp)
target_include_directories(${PACK_NAME} PUBLIC
	$<BUILD_INTERFACE:${CMAKE_CURRENT_LIST_DIR}/src>
)
target_compile_definitions(${PACK_NAME} PUBLIC RIGKIT_HAS_RIGLLAMA=1)
message(STATUS "Configured pack: ${PACK_NAME} (llama.cpp leaf)")
