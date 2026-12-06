#include "hwods/gpu/vulkan_fill.hpp"
#include "hwods/gpu/vulkan_pass_a.hpp"

#include <iostream>
#include <stdexcept>
#include <string>

int main(int argc, char** argv) {
  std::cout << "helmholtz-wods — Walk on Decomposed Subdomains (C++)\n";
  try {
    hwods::VulkanFillConfig config;
    for (int i = 1; i < argc; ++i) {
      const std::string arg = argv[i];
      auto need = [&](const char* name) -> std::string {
        if (i + 1 >= argc) throw std::runtime_error(std::string("missing value for ") + name);
        return argv[++i];
      };
      if (arg == "--pass-a") {
        hwods::run_pass_a_demo();
        return 0;
      }
      if (arg == "--res") {
        const int res = std::stoi(need("--res"));
        config.width = res;
        config.height = res;
      } else if (arg == "--walks-c") {
        config.walks_per_pixel = static_cast<uint32_t>(std::stoul(need("--walks-c")));
      } else if (arg == "--frames") {
        config.max_frames = static_cast<uint32_t>(std::stoul(need("--frames")));
      } else if (arg == "--scene") {
        const std::string scene = need("--scene");
        if (scene == "circle-box") config.circle_box = true;
        else if (scene != "example") throw std::runtime_error("unknown scene " + scene);
      } else if (arg == "--tiles") {
        config.tiles = static_cast<uint32_t>(std::stoul(need("--tiles")));
        if (config.tiles < 1) throw std::runtime_error("--tiles must be >= 1");
      } else if (arg == "--demo") {
        config.demo = true;
      } else if (arg == "--validate") {
        config.validate = true;
      } else if (arg == "--help") {
        std::cout << "Usage: helmholtz-wods [--pass-a] [--res 1080] [--walks-c 4] "
                     "[--frames N] [--scene example|circle-box] [--tiles 4] [--demo] "
                     "[--validate]\n";
        return 0;
      } else {
        throw std::runtime_error("unknown argument " + arg);
      }
    }
    std::cout << "Window: shared empty operator, Pass D phase. tiles "
              << config.tiles << "x" << config.tiles << ", demo "
              << (config.demo ? "1" : "0")
              << ". [ ] Dirichlet, WASD moves the box, R resets.\n";
    hwods::VulkanFillApp app(config);
    app.run();
  } catch (const std::exception& ex) {
    std::cerr << "Fatal: " << ex.what() << "\n";
    std::cerr << hwods::vulkan_loader_hint() << "\n";
    return 1;
  }
  return 0;
}
