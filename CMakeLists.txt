cmake_minimum_required(VERSION 3.24)

project(lif-snn-hpc
    VERSION 0.1.0
    LANGUAGES CXX
    DESCRIPTION "High-Performance Spiking Neural Network Simulator"
)

# ── C++20 Standard ──────────────────────────────────────────────
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# ── Options ─────────────────────────────────────────────────────
option(LIF_ENABLE_CUDA    "Enable CUDA GPU acceleration"       ON)
option(LIF_ENABLE_OPENMP  "Enable OpenMP parallelism"          ON)
option(LIF_ENABLE_MPI     "Enable MPI distributed computing"   ON)
option(BUILD_TESTING      "Build unit tests"                   ON)

# ── Compiler Warnings ──────────────────────────────────────────
include(cmake/CompilerWarnings.cmake)

# ── CUDA (conditional) ─────────────────────────────────────────
if(LIF_ENABLE_CUDA)
    include(CheckLanguage)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        if(NOT CMAKE_CUDA_ARCHITECTURES)
            set(CMAKE_CUDA_ARCHITECTURES native)
        endif()
        enable_language(CUDA)
        set(CMAKE_CUDA_STANDARD 20)
        set(CMAKE_CUDA_STANDARD_REQUIRED ON)
        message(STATUS "CUDA enabled — architectures: ${CMAKE_CUDA_ARCHITECTURES}")
    else()
        message(WARNING "CUDA requested but no compiler found — disabling")
        set(LIF_ENABLE_CUDA OFF)
    endif()
endif()

# ── OpenMP (conditional) ───────────────────────────────────────
if(LIF_ENABLE_OPENMP)
    find_package(OpenMP)
    if(NOT OpenMP_CXX_FOUND)
        message(WARNING "OpenMP requested but not found — disabling")
        set(LIF_ENABLE_OPENMP OFF)
    else()
        message(STATUS "OpenMP enabled — version ${OpenMP_CXX_VERSION}")
    endif()
endif()

# ── MPI (conditional) ──────────────────────────────────────────
if(LIF_ENABLE_MPI)
    find_package(MPI)
    if(NOT MPI_CXX_FOUND)
        message(WARNING "MPI requested but not found — disabling")
        set(LIF_ENABLE_MPI OFF)
    else()
        message(STATUS "MPI enabled — ${MPI_CXX_COMPILER}")
    endif()
endif()

# ── Third-party dependencies ───────────────────────────────────
include(FetchContent)

# nlohmann/json (header-only)
FetchContent_Declare(
    nlohmann_json
    GIT_REPOSITORY https://github.com/nlohmann/json.git
    GIT_TAG        v3.11.3
    GIT_SHALLOW    TRUE
)
FetchContent_MakeAvailable(nlohmann_json)

# ── Core Library ───────────────────────────────────────────────
add_library(lif_snn_core STATIC)
add_subdirectory(src)
lif_set_warnings(lif_snn_core)

target_include_directories(lif_snn_core
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)

target_link_libraries(lif_snn_core
    PUBLIC
        nlohmann_json::nlohmann_json
)

if(LIF_ENABLE_OPENMP)
    target_link_libraries(lif_snn_core PUBLIC OpenMP::OpenMP_CXX)
endif()

if(LIF_ENABLE_MPI)
    target_link_libraries(lif_snn_core PUBLIC MPI::MPI_CXX)
endif()

if(LIF_ENABLE_CUDA)
    find_package(CUDAToolkit REQUIRED)
    target_link_libraries(lif_snn_core PUBLIC CUDA::cudart)
endif()

# Generate config header with feature flags
configure_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/include/lif_snn/config_build.hpp.in
    ${CMAKE_CURRENT_BINARY_DIR}/include/lif_snn/config_build.hpp
    @ONLY
)
target_include_directories(lif_snn_core
    PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/include>
)

# ── Main Executable ────────────────────────────────────────────
add_executable(lif_snn_app src/main.cpp)
target_link_libraries(lif_snn_app PRIVATE lif_snn_core)
lif_set_warnings(lif_snn_app)

# ── Tests ──────────────────────────────────────────────────────
if(BUILD_TESTING)
    enable_testing()
    add_subdirectory(tests)
endif()
