#pragma once

#include "hwods/algo/sdf.hpp"
#include "hwods/algo/tiles.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

namespace hwods {

/// Host copy of `Frame` in shaders/pass_a.comp (std140).
struct PassAParams {
  std::array<float, 2> tank_size{1.f, 1.f};
  float k = 0.f;
  float eps = 1e-4f;
  uint32_t max_steps = 64;
  uint32_t walks_per_bucket = 64;
  uint32_t seed = 1;
  float radius_cap = 0.15f;
  uint32_t tile_nx = 4;
  uint32_t tile_ny = 4;
  /// Packed unique co-edges / Pass A dispatch count (`histogram_slots`).
  uint32_t slot_count = 0;
  /// All co-edges (`interface_slots`). Option B histogram is `N × (N+1)`.
  uint32_t interface_count = 0;
  float alpha = 1.f;
};

struct PassABin {
  int32_t re = 0;
  int32_t im = 0;
};

/// Headless Pass A: uniform Frame + SDF SSBO + histogram SSBO.
/// No swapchain — pass_a.comp does not write an image.
class VulkanPassA {
 public:
  VulkanPassA();
  ~VulkanPassA();

  VulkanPassA(const VulkanPassA&) = delete;
  VulkanPassA& operator=(const VulkanPassA&) = delete;

  /// Upload `params`, SDF nodes, and slotted co-edges from `grid`. Dispatch one thread
  /// per walk (`slot_count * walks_per_bucket`). Read `histogram_bins` back.
  std::vector<PassABin> dispatch(const PassAParams& params, const std::vector<SdfNode>& nodes,
                                 const TileGrid& grid, uint32_t histogram_bins);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

/// Circle, axis-aligned box, and rounded box inside a unit tank.
std::vector<SdfNode> demo_pass_a_nodes();

/// Dispatch the demo scene once. Throws if bin 0 disagrees with the CPU SDF.
void run_pass_a_demo();

}  // namespace hwods
