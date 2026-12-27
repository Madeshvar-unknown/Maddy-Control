cmake_minimum_required(VERSION 3.16)
project(maddy_llama LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Force -O3 -DNDEBUG even when Gradle runs assembleDebug so ggml/llama.cpp
# never fall back to unoptimized -O0 kernels.
set(CMAKE_C_FLAGS_DEBUG "-O3 -DNDEBUG" CACHE STRING "" FORCE)
set(CMAKE_CXX_FLAGS_DEBUG "-O3 -DNDEBUG" CACHE STRING "" FORCE)
set(CMAKE_C_FLAGS_RELEASE "-O3 -DNDEBUG" CACHE STRING "" FORCE)
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG" CACHE STRING "" FORCE)

# Repo root is four levels above app/src/main/cpp.
set(LLAMA_CPP_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../../third_party/llama.cpp"
    CACHE PATH "Path to the pinned ggml-org/llama.cpp checkout")

if(NOT EXISTS "${LLAMA_CPP_DIR}/CMakeLists.txt")
    message(FATAL_ERROR
        "Missing llama.cpp checkout at ${LLAMA_CPP_DIR}. "
        "Clone ggml-org/llama.cpp (tag b13709) into third_party/llama.cpp or pass -DLLAMA_CPP_DIR=...")
endif()

# Portable Android arm64-v8a build; link statically into libmaddy_llama.so.
option(MADDY_USE_KLEIDIAI "Enable Arm KleidiAI kernels in ggml" OFF)

set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_COMMON OFF CACHE BOOL "" FORCE)
set(LLAMA_OPENSSL OFF CACHE BOOL "" FORCE)
set(GGML_CPU_KLEIDIAI ${MADDY_USE_KLEIDIAI} CACHE BOOL "" FORCE)
set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
set(GGML_CPU_ALL_VARIANTS OFF CACHE BOOL "" FORCE)
set(GGML_CPU_ARM_ARCH "armv8.6-a+dotprod+i8mm+fp16" CACHE STRING "Target ARMv8.6-A feature set" FORCE)
set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
set(GGML_LLAMAFILE OFF CACHE BOOL "" FORCE)

message(STATUS "MaddyLlama: CMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE}")
message(STATUS "MaddyLlama: GGML_CPU_KLEIDIAI=${GGML_CPU_KLEIDIAI}")
message(STATUS "MaddyLlama: GGML_CPU_ARM_ARCH=${GGML_CPU_ARM_ARCH}")
message(STATUS "MaddyLlama: GGML_CPU_ALL_VARIANTS=${GGML_CPU_ALL_VARIANTS}")
message(STATUS "MaddyLlama: CMAKE_C_FLAGS_DEBUG=${CMAKE_C_FLAGS_DEBUG}")
message(STATUS "MaddyLlama: CMAKE_CXX_FLAGS_DEBUG=${CMAKE_CXX_FLAGS_DEBUG}")
message(STATUS "MaddyLlama: CMAKE_C_FLAGS_RELEASE=${CMAKE_C_FLAGS_RELEASE}")
message(STATUS "MaddyLlama: CMAKE_CXX_FLAGS_RELEASE=${CMAKE_CXX_FLAGS_RELEASE}")

add_subdirectory("${LLAMA_CPP_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/llama_cpp" EXCLUDE_FROM_ALL)

add_library(maddy_llama SHARED maddy_llama.cpp)

target_compile_options(maddy_llama PRIVATE -O3 -DNDEBUG)

target_include_directories(maddy_llama PRIVATE
    "${LLAMA_CPP_DIR}/include"
    "${LLAMA_CPP_DIR}/ggml/include"
)

find_library(LOG_LIB log)

target_link_libraries(maddy_llama PRIVATE
    llama
    ${LOG_LIB}
)
