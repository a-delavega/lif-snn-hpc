#include "lif_snn/config_build.hpp"

#include <gtest/gtest.h>

#include <string>

// Placeholder test — validates build infrastructure works
TEST(InfrastructureTest, ProjectVersionIsNotEmpty) {
    EXPECT_NE(std::string(lif_snn::PROJECT_VERSION), "");
}

TEST(InfrastructureTest, PlaceholderCompiles) {
    // If this test runs, the build system works end-to-end
    EXPECT_TRUE(true);
}
