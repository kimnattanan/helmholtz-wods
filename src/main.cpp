#include "hwods/gpu/vulkan_fill.hpp"
#include "hwods/gpu/vulkan_pass_a.hpp"

#include <iostream>
#include <stdexcept>
#include <string>

int main(int argc, char** argv) {
  std::cout << "helmholtz-wods — Walk on Decomposed Subdomains (C++)\n";
  try {
    if (argc > 1 && std::string(argv[1]) == "--pass-a") {
      hwods::run_pass_a_demo();
      return 0;
    }
    std::cout << "Window: Pass A, Pass B, one Pass C, then Pass D phase each frame.\n";
    hwods::VulkanFillApp app;
    app.run();
  } catch (const std::exception& ex) {
    std::cerr << "Fatal: " << ex.what() << "\n";
    std::cerr << hwods::vulkan_loader_hint() << "\n";
    return 1;
  }
  return 0;
}
