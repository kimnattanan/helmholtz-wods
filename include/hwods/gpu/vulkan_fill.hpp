#pragma once

#include <cstdint>
#include <memory>
#include <string>

struct GLFWwindow;

namespace hwods {

struct VulkanFillConfig {
  int width = 720;
  int height = 720;
  uint32_t walks_per_pixel = 16;
  /// Stop after this many presented frames. 0 runs until the window closes.
  uint32_t max_frames = 0;
  /// Tile grid is tiles × tiles. Both axes share this one value.
  uint32_t tiles = 4;
  /// Pass D demo shading. 1 enables the moving phase and the color mix.
  bool demo = false;
  bool circle_box = false;
  /// Enable `VK_LAYER_KHRONOS_validation` and the debug-utils messenger.
  /// Off by default so timing runs stay layer-off.
  bool validate = false;
};

/// GLFW window. Default scene is `make_example_scene`.
/// Startup runs Pass A (unique + one empty tile), CPU `I − Q`, then Pass C.
/// Later frames are Pass D phase only, unless `[` `]`, WASD, `R`, or a resize asks
/// for Pass B/C or a local Pass A.
class VulkanFillApp {
 public:
  explicit VulkanFillApp(VulkanFillConfig config = {});
  ~VulkanFillApp();

  VulkanFillApp(const VulkanFillApp&) = delete;
  VulkanFillApp& operator=(const VulkanFillApp&) = delete;

  /// Blocking event loop until the window closes. Throws std::runtime_error on fatal GPU errors.
  void run();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

std::string vulkan_loader_hint();

}  // namespace hwods
