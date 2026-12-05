#pragma once

#include "hwods/algo/sdf.hpp"
#include "hwods/algo/tiles.hpp"
#include "hwods/eval/fdm.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace hwods {

/// Host copy of `Frame` in shaders/pass_c.comp (std140, 80 bytes).
struct PassCParams {
  std::array<float, 2> tank_size{1.f, 1.f};
  uint32_t width = 32;
  uint32_t height = 32;
  float k = 2.f;
  float eps = 1e-4f;
  uint32_t max_steps = 64;
  float phase = 0.f;
  uint32_t walks_per_pixel = 64;
  uint32_t seed = 1;
  float radius_cap = 0.15f;
  uint32_t tile_nx = 4;
  uint32_t tile_ny = 4;
  /// Packed unique co-edges in the SSBO (`histogram_slots`).
  uint32_t slot_count = 0;
  /// All co-edges (`interface_slots`).
  uint32_t interface_count = 0;
  float alpha = 1.f;
  /// 1: ignore tiles and walk to tank Dirichlet (pure Walk on Stars). Window leaves this 0.
  uint32_t skip_tiles = 0;
};

/// Headless Pass C runner: dispatches shaders/pass_c.comp into an RG32F storage image
/// and reads back `width * height` Complex32 values (row-major `j * width + i`).
class VulkanPassC {
 public:
  VulkanPassC();
  ~VulkanPassC();

  VulkanPassC(const VulkanPassC&) = delete;
  VulkanPassC& operator=(const VulkanPassC&) = delete;

  std::vector<Complex32> dispatch(const PassCParams& params,
                                  const std::vector<SdfNode>& nodes,
                                  const TileGrid& grid,
                                  std::span<const Complex32> u_interface);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace hwods
