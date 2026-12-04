#include "hwods/algo/pass_c.hpp"

#include "hwods/algo/weight.hpp"
#include "hwods/eval/laplace.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>

namespace hwods {
namespace {

float unit_random(uint32_t& seed) {
  seed = seed * 1664525u + 1013904223u;
  return static_cast<float>(seed >> 8) / static_cast<float>(1u << 24);
}

std::optional<float> pass_c_step_weight(const WalkConfig& cfg, float radius) {
  if (cfg.helmholtz) return helmholtz_step_weight(cfg.k, radius);
  return laplace_step_weight();
}

std::array<float, 2> sample_full_direction(uint32_t& seed) {
  const float u = unit_random(seed);
  const float theta = std::numbers::pi_v<float> * 2.f * u;
  return {std::cos(theta), std::sin(theta)};
}

/// Find the 4 co-edge slots (TileSide: left, right, bottom, top) surrounding tile `(ti, tj)`.
/// Matches pass_c.comp's `source_slots[4]` (-1 means unslotted or outer tank wall).
std::array<int32_t, 4> tile_co_edge_slots(const TileGrid& grid, uint32_t ti, uint32_t tj) {
  std::array<int32_t, 4> slots{-1, -1, -1, -1};
  const std::size_t vert_count =
      static_cast<std::size_t>(grid.ny) * (grid.nx - 1u);

  if (ti > 0u) {
    const std::size_t idx = static_cast<std::size_t>(tj) * (grid.nx - 1u) + (ti - 1u);
    if (grid.co_edges[idx].histogram_slot.has_value()) {
      slots[0] = static_cast<int32_t>(*grid.co_edges[idx].histogram_slot);
    }
  }
  if (ti + 1u < grid.nx) {
    const std::size_t idx = static_cast<std::size_t>(tj) * (grid.nx - 1u) + ti;
    if (grid.co_edges[idx].histogram_slot.has_value()) {
      slots[1] = static_cast<int32_t>(*grid.co_edges[idx].histogram_slot);
    }
  }
  if (tj > 0u) {
    const std::size_t idx =
        vert_count + static_cast<std::size_t>(tj - 1u) * grid.nx + ti;
    if (grid.co_edges[idx].histogram_slot.has_value()) {
      slots[2] = static_cast<int32_t>(*grid.co_edges[idx].histogram_slot);
    }
  }
  if (tj + 1u < grid.ny) {
    const std::size_t idx = vert_count + static_cast<std::size_t>(tj) * grid.nx + ti;
    if (grid.co_edges[idx].histogram_slot.has_value()) {
      slots[3] = static_cast<int32_t>(*grid.co_edges[idx].histogram_slot);
    }
  }
  return slots;
}

/// Sort the 4 tile-edge distances ascending, returning sorted distances and edge IDs (0..3).
/// Matches the 5-comparator sorting network in shaders/pass_c.comp `source_tile_distance`.
void sorted_tile_distances(std::array<float, 2> p, const Tile& tile,
                           std::array<float, 4>& d, std::array<uint32_t, 4>& id) {
  d = {
      p[0] - tile.min[0],
      tile.max[0] - p[0],
      p[1] - tile.min[1],
      tile.max[1] - p[1],
  };
  id = {0u, 1u, 2u, 3u};
  auto cmp_swap = [&](int a, int b) {
    if (d[a] > d[b]) {
      std::swap(d[a], d[b]);
      std::swap(id[a], id[b]);
    }
  };
  cmp_swap(0, 1);
  cmp_swap(2, 3);
  cmp_swap(0, 2);
  cmp_swap(1, 3);
  cmp_swap(1, 2);
}

enum class PassCHit {
  None,
  Dirichlet,
  ZeroNeumann,
};

struct PassCStepResult {
  bool ok = false;
  std::array<float, 2> to{0.f, 0.f};
  float weight = 1.f;
  PassCHit boundary = PassCHit::None;
  int32_t hit_slot = -1;
};

PassCStepResult pass_c_walk_step(const SceneSdf& scene, std::array<float, 2> p,
                                 const Tile& tile,
                                 const std::array<int32_t, 4>& source_slots,
                                 const WalkConfig& cfg, bool skip_tile_boundary,
                                 uint32_t& seed) {
  PassCStepResult out;
  const SdfQuery q = scene.query(p, cfg.eps);
  if (q.distance <= cfg.eps) {
    out.ok = true;
    out.to = p;
    out.weight = 1.f;
    out.boundary = (q.boundary == BoundaryKind::Dirichlet) ? PassCHit::Dirichlet
                                                           : PassCHit::ZeroNeumann;
    return out;
  }

  float radius = std::min(q.distance, cfg.radius_cap);
  if (!skip_tile_boundary) {
    std::array<float, 4> edge_dist{};
    std::array<uint32_t, 4> edge_id{};
    sorted_tile_distances(p, tile, edge_dist, edge_id);
    for (int i = 0; i < 4; ++i) {
      const int32_t slot = source_slots[edge_id[i]];
      if (slot != -1 && edge_dist[i] < cfg.eps) {
        out.ok = true;
        out.to = p;
        out.weight = 1.f;
        out.boundary = PassCHit::None;
        out.hit_slot = slot;
        return out;
      }
      radius = std::min(radius, edge_dist[i]);
    }
  }

  const auto w = pass_c_step_weight(cfg, radius);
  if (!w) return out;

  const auto dir = sample_full_direction(seed);
  std::array<float, 2> to{p[0] + dir[0] * radius, p[1] + dir[1] * radius};

  const SdfQuery q_to = scene.query(to, cfg.eps);
  PassCHit boundary = PassCHit::None;
  if (q_to.distance <= cfg.eps) {
    to = {to[0] - q_to.gradient[0] * q_to.distance,
          to[1] - q_to.gradient[1] * q_to.distance};
    boundary = (q_to.boundary == BoundaryKind::Dirichlet) ? PassCHit::Dirichlet
                                                          : PassCHit::ZeroNeumann;
    if (boundary == PassCHit::ZeroNeumann) {
      to = {to[0] + q_to.gradient[0] * cfg.eps * 2.f,
            to[1] + q_to.gradient[1] * cfg.eps * 2.f};
    }
  }

  out.ok = true;
  out.to = to;
  out.weight = *w;
  out.boundary = boundary;
  return out;
}

}  // namespace

uint32_t pass_c_walk_seed(uint32_t seed0, uint32_t px, uint32_t py,
                          uint32_t width, uint32_t walk_index) {
  const uint32_t linear = px + py * width;
  uint32_t s = seed0 + linear;
  s = s * 1664525u + 1013904223u;
  s += walk_index;
  s = s * 1664525u + 1013904223u;
  s = s * 1664525u + 1013904223u;
  return s;
}

Complex32 estimate_pass_c_at_point(const SceneSdf& scene, const TileGrid& grid,
                                   std::span<const Complex32> u_interface,
                                   std::array<float, 2> p0, const WalkConfig& cfg,
                                   uint32_t walks_per_pixel, uint32_t seed0,
                                   uint32_t px, uint32_t py, uint32_t width,
                                   bool* used_empty_fallback) {
  if (used_empty_fallback) *used_empty_fallback = false;
  if (walks_per_pixel == 0u) return Complex32::zero();
  if (!scene.obstacles.empty() && scene.obstacle_distance(p0) < cfg.eps) {
    return Complex32::zero();
  }

  const float tile_w = scene.tank_size[0] / static_cast<float>(grid.nx);
  const float tile_h = scene.tank_size[1] / static_cast<float>(grid.ny);
  const uint32_t ti = std::min(
      static_cast<uint32_t>(std::max(0.f, std::floor(p0[0] / tile_w))),
      grid.nx - 1u);
  const uint32_t tj = std::min(
      static_cast<uint32_t>(std::max(0.f, std::floor(p0[1] / tile_h))),
      grid.ny - 1u);

  const Tile& tile = grid.tiles[static_cast<std::size_t>(tj) * grid.nx + ti];
  const bool skip_tile_boundary = !tile.touches_obstacle;
  if (used_empty_fallback) *used_empty_fallback = skip_tile_boundary;

  const std::array<int32_t, 4> source_slots =
      skip_tile_boundary ? std::array<int32_t, 4>{-1, -1, -1, -1}
                         : tile_co_edge_slots(grid, ti, tj);

  Complex32 accum = Complex32::zero();
  for (uint32_t w_id = 0; w_id < walks_per_pixel; ++w_id) {
    uint32_t seed = pass_c_walk_seed(seed0, px, py, width, w_id);
    std::array<float, 2> p = p0;
    float total_weight = 1.f;
    Complex32 result = Complex32::zero();

    for (uint32_t step_idx = 0; step_idx < cfg.max_steps; ++step_idx) {
      const PassCStepResult step = pass_c_walk_step(
          scene, p, tile, source_slots, cfg, skip_tile_boundary, seed);
      if (!step.ok) break;
      total_weight *= step.weight;
      p = step.to;

      if (step.hit_slot != -1) {
        const std::size_t slot = static_cast<std::size_t>(step.hit_slot);
        if (slot < u_interface.size()) {
          result = u_interface[slot] * total_weight;
        }
        break;
      }
      if (step.boundary == PassCHit::ZeroNeumann) continue;
      if (step.boundary == PassCHit::Dirichlet) {
        const float u_b = dirichlet_on_boundary(p[0], p[1], scene.tank_size[0]);
        result = Complex32{total_weight * u_b, 0.f};
        break;
      }
    }
    accum = accum + result;
  }

  return accum / static_cast<float>(walks_per_pixel);
}

PassCField evaluate_pass_c_field(const SceneSdf& scene, const TileGrid& grid,
                                 std::span<const Complex32> u_interface,
                                 std::size_t nx, std::size_t ny,
                                 const WalkConfig& cfg,
                                 uint32_t walks_per_pixel, uint32_t seed0) {
  PassCField field;
  field.nx = nx;
  field.ny = ny;
  field.tank_size = scene.tank_size;
  field.values.assign(nx * ny, Complex32::zero());
  if (nx == 0 || ny == 0) return field;

  const float hx = scene.tank_size[0] / static_cast<float>(nx);
  const float hy = scene.tank_size[1] / static_cast<float>(ny);

  for (std::size_t j = 0; j < ny; ++j) {
    const float y = (static_cast<float>(j) + 0.5f) * hy;
    for (std::size_t i = 0; i < nx; ++i) {
      const float x = (static_cast<float>(i) + 0.5f) * hx;
      const std::array<float, 2> p0{x, y};
      if (!scene.obstacles.empty() && scene.obstacle_distance(p0) < cfg.eps) {
        field.values[field.idx(i, j)] = Complex32::zero();
        continue;
      }
      bool used_empty_fallback = false;
      field.values[field.idx(i, j)] = estimate_pass_c_at_point(
          scene, grid, u_interface, p0, cfg, walks_per_pixel, seed0,
          static_cast<uint32_t>(i), static_cast<uint32_t>(j),
          static_cast<uint32_t>(nx), &used_empty_fallback);
      if (used_empty_fallback) {
        ++field.empty_tile_pixels;
      } else {
        ++field.obstacle_tile_pixels;
      }
    }
  }
  return field;
}

}  // namespace hwods
