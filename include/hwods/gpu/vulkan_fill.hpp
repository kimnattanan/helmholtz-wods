#pragma once

#include <cstdint>
#include <memory>
#include <string>

struct GLFWwindow;

namespace hwods {

/// GLFW window + Vulkan compute fill of the swapchain.
/// Once at startup, uploads the week-3 Pass B stub (`u = 1 - midpoint_x`) and
/// dispatches pass_c.comp into an RG32F field. The window still presents fill.comp.
class VulkanFillApp {
 public:
  // explicit VulkanFillApp(int width = 720, int height = 720);
  explicit VulkanFillApp(int width = 720, int height = 720);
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
