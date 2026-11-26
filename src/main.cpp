#include "lif_snn/config_build.hpp"

#include <iostream>

int main() {
    std::cout << "lif-snn-hpc v" << lif_snn::PROJECT_VERSION << "\n";
    std::cout << "Build configuration:\n";
    std::cout << "  CUDA:   " << (LIF_ENABLE_CUDA ? "ON" : "OFF") << "\n";
    std::cout << "  OpenMP: " << (LIF_ENABLE_OPENMP ? "ON" : "OFF") << "\n";
    std::cout << "  MPI:    " << (LIF_ENABLE_MPI ? "ON" : "OFF") << "\n";
    return 0;
}
