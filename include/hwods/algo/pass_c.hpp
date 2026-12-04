#pragma once

#include "hwods/algo/sdf.hpp"
#include "hwods/algo/tiles.hpp"
#include "hwods/algo/walk_on_stars.hpp"
#include "hwods/eval/fdm.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace hwods {

struct PassCField {
  std::size_t nx = 0;
  std::size_t ny = 0;
  std::array<float, 2> tank_size{1.f, 1.f};
  /// Row-major complex field values: values[j * nx + i].
  std::vector<Complex32> values;
  /// Water cells evaluated inside obstacle-touching tiles (short walks to co-edge / tank wall).
  uint32_t obstacle_tile_pixels = 0;
  /// Water cells evaluated with the Week 3 empty-tile fallback (straight walk to tank Dirichlet).
  uint32_t empty_tile_pixels = 0;

  std::size_t idx(std::size_t i, std::size_t j) const { return j * nx + i; }
};

/// Mix per-pixel, per-walk LCG seed matching `mix_seed` in shaders/pass_c.comp.
uint32_t pass_c_walk_seed(uint32_t seed0, uint32_t px, uint32_t py,
                          uint32_t width, uint32_t walk_index);

/// CPU Pass C estimator at a single point `p0`:
/// - Inside an obstacle (`obstacle_distance(p0) < cfg.eps`): returns 0.
/// - In an obstacle-touching tile: short Helmholtz walk inside the tile until a slotted co-edge
///   (`weight * u_interface[slot]`) or the outer tank Dirichlet wall (`weight * (1 - x / W)`).
/// - In an empty tile (`!tile.touches_obstacle`, Week 3 fallback): skips tile boundary caps and
///   walks straight to the outer tank Dirichlet wall with the same Helmholtz weights.
Complex32 estimate_pass_c_at_point(const SceneSdf& scene, const TileGrid& grid,
                                   std::span<const Complex32> u_interface,
                                   std::array<float, 2> p0, const WalkConfig& cfg,
                                   uint32_t walks_per_pixel, uint32_t seed0,
                                   uint32_t px = 0, uint32_t py = 0,
                                   uint32_t width = 1,
                                   bool* used_empty_fallback = nullptr);

/// CPU Pass C reference over a regular nx × ny grid matching shaders/pass_c.comp.
PassCField evaluate_pass_c_field(const SceneSdf& scene, const TileGrid& grid,
                                 std::span<const Complex32> u_interface,
                                 std::size_t nx, std::size_t ny,
                                 const WalkConfig& cfg,
                                 uint32_t walks_per_pixel, uint32_t seed0);

}  // namespace hwods
