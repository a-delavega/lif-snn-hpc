include(FetchContent)

FetchContent_Declare(
    googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG        v1.14.0
    GIT_SHALLOW    TRUE
)

# Prevent GoogleTest from overriding our compiler/linker options
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

include(GoogleTest)

# ── Test executable ────────────────────────────────────────────
add_executable(lif_snn_tests
    test_placeholder.cpp
    test_config.cpp
    test_neuron_lif.cpp
    test_network_csr.cpp
)

target_link_libraries(lif_snn_tests
    PRIVATE
        lif_snn_core
        GTest::gtest_main
)

lif_set_warnings(lif_snn_tests)
gtest_discover_tests(lif_snn_tests)
