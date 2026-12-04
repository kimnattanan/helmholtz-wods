#include "hwods/algo/walk_on_stars.hpp"

#include "hwods/algo/sdf.hpp"
#include "hwods/algo/weight.hpp"
#include "hwods/eval/laplace.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>

namespace hwods {
namespace {

float unit_random(uint32_t& seed) {
  seed = seed * 1664525u + 1013904223u;
  return static_cast<float>(seed >> 8) / static_cast<float>(1u << 24);
}

std::optional<float> step_weight(const WalkConfig& cfg, float radius) {
  if (cfg.helmholtz) return helmholtz_step_weight(cfg.k, radius);
  return laplace_step_weight();
}

float start_edge_distance(std::array<float, 2> p, const Tile& tile,
                          uint32_t kind_idx, uint32_t start_edge) {
  switch ((kind_idx << 1u) | start_edge) {
    case 0u:
      return p[0] - tile.min[0];  // left
    case 1u:
      return tile.max[0] - p[0];  // right
    case 2u:
      return p[1] - tile.min[1];  // bottom
    default:
      return tile.max[1] - p[1];  // top
  }
}

float source_tile_distance(std::array<float, 2> p, const Tile& tile,
                           uint32_t kind_idx, uint32_t start_edge,
                           bool drop_start_edge) {
  if (drop_start_edge) {
    if (kind_idx == 0u) {
      const float dx =
          (start_edge == 1u) ? (p[0] - tile.min[0]) : (tile.max[0] - p[0]);
      return std::min(dx, std::min(p[1] - tile.min[1], tile.max[1] - p[1]));
    }
    const float dy =
        (start_edge == 1u) ? (p[1] - tile.min[1]) : (tile.max[1] - p[1]);
    return std::min(std::min(p[0] - tile.min[0], tile.max[0] - p[0]), dy);
  }
  return std::min(std::min(p[0] - tile.min[0], tile.max[0] - p[0]),
                  std::min(p[1] - tile.min[1], tile.max[1] - p[1]));
}

std::array<float, 2> sample_co_edge_direction(uint32_t& seed, uint32_t kind_idx,
                                              uint32_t start_edge,
                                              bool drop_start_edge) {
  float u = unit_random(seed);
  if (drop_start_edge) {
    constexpr std::array<float, 4> kOffsets{-0.25f, 0.25f, 0.f, 0.5f};
    u = u * 0.5f + kOffsets[(kind_idx << 1u) | start_edge];
  }
  const float theta = std::numbers::pi_v<float> * 2.f * u;
  return {std::cos(theta), std::sin(theta)};
}

struct TileBoundaryHit {
  CoEdgeExitKind exit = CoEdgeExitKind::None;
  std::optional<uint32_t> dest_slot;
};

std::optional<TileBoundaryHit> check_tile_boundary_exit(
    const TileGrid& grid, TileId source_tile, const Tile& tile,
    std::array<float, 2> p, float eps, uint32_t kind_idx, uint32_t start_edge,
    bool drop_start_edge) {
  const std::array<float, 4> side_dist{
      p[0] - tile.min[0],  // 0: left
      tile.max[0] - p[0],  // 1: right
      p[1] - tile.min[1],  // 2: bottom
      tile.max[1] - p[1],  // 3: top
  };
  const uint32_t start_side = (kind_idx << 1u) | start_edge;

  uint32_t best_side = 4u;
  float best_dist = std::numeric_limits<float>::infinity();
  for (uint32_t side = 0; side < 4u; ++side) {
    if (drop_start_edge && side == start_side) continue;
    if (side_dist[side] < best_dist) {
      best_dist = side_dist[side];
      best_side = side;
    }
  }

  if (best_side >= 4u || best_dist > eps) return std::nullopt;

  const uint32_t ti = source_tile.value % grid.nx;
  const uint32_t tj = source_tile.value / grid.nx;

  if ((best_side == 0u && ti == 0u) ||
      (best_side == 1u && ti + 1u == grid.nx) ||
      (best_side == 2u && tj == 0u) ||
      (best_side == 3u && tj + 1u == grid.ny)) {
    return TileBoundaryHit{CoEdgeExitKind::Dirichlet, std::nullopt};
  }

  const std::size_t vert_count =
      static_cast<std::size_t>(grid.ny) * (grid.nx - 1u);
  std::size_t edge_idx = 0;
  switch (best_side) {
    case 0u:
      edge_idx = static_cast<std::size_t>(tj) * (grid.nx - 1u) + (ti - 1u);
      break;
    case 1u:
      edge_idx = static_cast<std::size_t>(tj) * (grid.nx - 1u) + ti;
      break;
    case 2u:
      edge_idx = vert_count + static_cast<std::size_t>(tj - 1u) * grid.nx + ti;
      break;
    default:
      edge_idx = vert_count + static_cast<std::size_t>(tj) * grid.nx + ti;
      break;
  }

  const CoEdge& hit_edge = grid.co_edges[edge_idx];
  if (!hit_edge.histogram_slot.has_value()) {
    // Reached an empty (unslotted) tile edge: terminate and add nothing.
    return TileBoundaryHit{CoEdgeExitKind::None, std::nullopt};
  }
  return TileBoundaryHit{CoEdgeExitKind::CoEdge, hit_edge.histogram_slot};
}

}  // namespace

std::array<float, 2> sample_direction(uint32_t& seed) {
  const float u = unit_random(seed);
  const float theta = std::numbers::pi_v<float> * 2.f * u;
  return {std::cos(theta), std::sin(theta)};
}

std::optional<WalkStep> walk_step(const SceneSdf& scene, std::array<float, 2> p,
                                  const WalkConfig& cfg, uint32_t& seed) {
  const SdfQuery q = scene.query(p, cfg.eps);
  if (q.distance <= cfg.eps) {
    return WalkStep{p, p, 0.f, 1.f, q.boundary};
  }

  float radius = std::min(q.distance, cfg.radius_cap);
  auto weight = step_weight(cfg, radius);

  if (!weight) return std::nullopt;

  const auto dir = sample_direction(seed);
  std::array<float, 2> to{p[0] + dir[0] * radius, p[1] + dir[1] * radius};

  const SdfQuery q_to = scene.query(to, cfg.eps);
  std::optional<BoundaryKind> hit;
  if (q_to.distance <= cfg.eps) {
    to = {to[0] - q_to.gradient[0] * q_to.distance,
          to[1] - q_to.gradient[1] * q_to.distance};
    hit = q_to.boundary;
    if (hit == BoundaryKind::ZeroNeumann) {
      const auto n = q_to.gradient;
      to = {to[0] + n[0] * cfg.eps * 2.f, to[1] + n[1] * cfg.eps * 2.f};
    }
  }

  return WalkStep{p, to, radius, *weight, hit};
}

WalkResult walk_until_boundary(const SceneSdf& scene, std::array<float, 2> p,
                               const WalkConfig& cfg, uint32_t& seed) {
  WalkResult result;
  result.endpoint = p;
  result.total_weight = 1.f;

  for (uint32_t i = 0; i < cfg.max_steps; ++i) {
    const auto step = walk_step(scene, p, cfg, seed);
    if (!step) break;
    result.total_weight *= step->weight;
    p = step->to;
    const auto hit = step->hit_boundary;
    result.steps.push_back(*step);

    if (hit == BoundaryKind::Dirichlet) {
      result.terminated_on = hit;
      break;
    }
  }

  result.endpoint = p;
  return result;
}

TileId source_tile_for_co_edge(const TileGrid& grid, const CoEdge& edge) {
  if (grid.tiles[edge.left_or_bottom.value].touches_obstacle) {
    return edge.left_or_bottom;
  }
  return edge.right_or_top;
}

uint32_t co_edge_walk_seed(uint32_t seed0, uint32_t slot, uint32_t walk_index) {
  uint32_t s = seed0 + slot;
  s = s * 1664525u + 1013904223u;
  s += walk_index;
  s = s * 1664525u + 1013904223u;
  s = s * 1664525u + 1013904223u;
  return s;
}

CoEdgeWalkResult walk_from_co_edge(const SceneSdf& scene, const TileGrid& grid,
                                   const CoEdge& edge, TileId source_tile,
                                   const WalkConfig& cfg, uint32_t& seed) {
  CoEdgeWalkResult result;
  if (edge.kind == CoEdgeKind::SharedEmpty ||
      source_tile.value >= grid.tiles.size()) {
    return result;
  }

  const Tile& tile = grid.tiles[source_tile.value];
  const uint32_t kind_idx =
      (edge.kind == CoEdgeKind::InteriorHorizontal) ? 1u : 0u;

  const float t = unit_random(seed);
  std::array<float, 2> p{
      edge.a[0] + (edge.b[0] - edge.a[0]) * t,
      edge.a[1] + (edge.b[1] - edge.a[1]) * t,
  };

  uint32_t start_edge = 0u;
  if (kind_idx == 0u) {
    start_edge = (tile.max[0] <= edge.a[0] + cfg.eps) ? 1u : 0u;
    p[0] += cfg.eps * (start_edge == 0u ? 2.f : -2.f);
  } else {
    start_edge = (tile.max[1] <= edge.a[1] + cfg.eps) ? 1u : 0u;
    p[1] += cfg.eps * (start_edge == 0u ? 2.f : -2.f);
  }
  bool drop_start_edge = true;

  result.endpoint = p;
  result.total_weight = 1.f;

  for (uint32_t i = 0; i < cfg.max_steps; ++i) {
    if (i > 0u && drop_start_edge) {
      if (start_edge_distance(p, tile, kind_idx, start_edge) > 2.5f * cfg.eps) {
        drop_start_edge = false;
      }
    }

    const SdfQuery q = scene.query(p, cfg.eps);
    if (q.distance <= cfg.eps) {
      result.endpoint = p;
      result.exit = (q.boundary == BoundaryKind::Dirichlet)
                        ? CoEdgeExitKind::Dirichlet
                        : CoEdgeExitKind::None;
      return result;
    }

    const float tile_dist =
        source_tile_distance(p, tile, kind_idx, start_edge, drop_start_edge);
    if (tile_dist <= cfg.eps) {
      if (const auto hit = check_tile_boundary_exit(
              grid, source_tile, tile, p, cfg.eps, kind_idx, start_edge,
              drop_start_edge)) {
        result.endpoint = {std::clamp(p[0], 0.f, scene.tank_size[0]),
                           std::clamp(p[1], 0.f, scene.tank_size[1])};
        result.exit = hit->exit;
        result.dest_slot = hit->dest_slot;
        return result;
      }
      result.endpoint = p;
      result.exit = CoEdgeExitKind::None;
      return result;
    }

    float radius = std::min(q.distance, cfg.radius_cap);
    radius = std::min(radius, tile_dist);

    const auto weight = step_weight(cfg, radius);
    if (!weight) {
      result.endpoint = p;
      result.exit = CoEdgeExitKind::None;
      return result;
    }

    const auto dir =
        sample_co_edge_direction(seed, kind_idx, start_edge, drop_start_edge);
    std::array<float, 2> to{p[0] + dir[0] * radius, p[1] + dir[1] * radius};

    result.total_weight *= *weight;
    result.steps_taken = i + 1u;

    const SdfQuery q_to = scene.query(to, cfg.eps);
    if (q_to.distance <= cfg.eps) {
      to = {to[0] - q_to.gradient[0] * q_to.distance,
            to[1] - q_to.gradient[1] * q_to.distance};
      if (q_to.boundary == BoundaryKind::Dirichlet) {
        result.endpoint = {std::clamp(to[0], 0.f, scene.tank_size[0]),
                           std::clamp(to[1], 0.f, scene.tank_size[1])};
        result.exit = CoEdgeExitKind::Dirichlet;
        return result;
      }
      // ZeroNeumann reflection: push 2*eps along outward water gradient.
      to = {to[0] + q_to.gradient[0] * cfg.eps * 2.f,
            to[1] + q_to.gradient[1] * cfg.eps * 2.f};
    }

    if (const auto hit = check_tile_boundary_exit(
            grid, source_tile, tile, to, cfg.eps, kind_idx, start_edge,
            drop_start_edge)) {
      result.endpoint = {std::clamp(to[0], 0.f, scene.tank_size[0]),
                         std::clamp(to[1], 0.f, scene.tank_size[1])};
      result.exit = hit->exit;
      result.dest_slot = hit->dest_slot;
      return result;
    }

    p = to;
  }

  result.endpoint = p;
  result.exit = CoEdgeExitKind::None;
  return result;
}

CoEdgeWalkResult walk_from_co_edge(const SceneSdf& scene, const TileGrid& grid,
                                   const CoEdge& edge, const WalkConfig& cfg,
                                   uint32_t& seed) {
  return walk_from_co_edge(scene, grid, edge, source_tile_for_co_edge(grid, edge),
                           cfg, seed);
}

PassAHistogram build_pass_a_histogram(const SceneSdf& scene, const TileGrid& grid,
                                      const WalkConfig& cfg,
                                      uint32_t walks_per_bucket, uint32_t seed0) {
  PassAHistogram hist;
  hist.slot_count = grid.histogram_slots;
  hist.q.assign(static_cast<std::size_t>(hist.slot_count) * hist.slot_count,
                Complex32::zero());
  hist.b.assign(hist.slot_count, Complex32::zero());

  if (hist.slot_count == 0u || walks_per_bucket == 0u) return hist;

  const float inv_walks = 1.f / static_cast<float>(walks_per_bucket);

  for (const CoEdge& edge : grid.co_edges) {
    if (!edge.histogram_slot.has_value()) continue;
    const uint32_t s = *edge.histogram_slot;
    const TileId source_tile = source_tile_for_co_edge(grid, edge);

    for (uint32_t w = 0; w < walks_per_bucket; ++w) {
      uint32_t walk_seed = co_edge_walk_seed(seed0, s, w);
      const CoEdgeWalkResult res =
          walk_from_co_edge(scene, grid, edge, source_tile, cfg, walk_seed);

      if (res.exit == CoEdgeExitKind::CoEdge && res.dest_slot.has_value()) {
        hist.q_at(s, *res.dest_slot).re += res.total_weight * inv_walks;
      } else if (res.exit == CoEdgeExitKind::Dirichlet) {
        const float u_b = dirichlet_on_boundary(
            res.endpoint[0], res.endpoint[1], scene.tank_size[0]);
        hist.b[s].re += res.total_weight * u_b * inv_walks;
      }
      // CoEdgeExitKind::None (including empty tile edge exits) adds nothing.
    }
  }

  return hist;
}

WosEstimate estimate_wos_at_point(const SceneSdf& scene, std::array<float, 2> p,
                                  const WalkConfig& cfg, uint32_t walks,
                                  uint32_t& seed) {
  WosEstimate est;
  if (walks == 0) return est;

  if (scene.obstacle_distance(p) <= 0.f) {
    return est;
  }

  float acc = 0.f;
  uint32_t valid_walks = 0;

  for (uint32_t w = 0; w < walks; ++w) {
    const auto walk = walk_until_boundary(scene, p, cfg, seed);
    if (walk.terminated_on == BoundaryKind::Dirichlet ||
        scene.tank_wall_distance(walk.endpoint) <= cfg.eps * 2.f) {
      const float u_b =
          dirichlet_on_boundary(walk.endpoint[0], walk.endpoint[1], scene.tank_size[0]);
      acc += walk.total_weight * u_b;
      valid_walks++;
    }
  }

  est.walks_completed = valid_walks;
  if (valid_walks > 0) {
    est.value = Complex32{acc / static_cast<float>(valid_walks), 0.f};
  }
  return est;
}

std::vector<Complex32> estimate_wos_field(const SceneSdf& scene,
                                         std::size_t nx, std::size_t ny,
                                         const WalkConfig& cfg,
                                         uint32_t walks_per_point,
                                         uint32_t seed) {
  std::vector<Complex32> field;
  field.reserve(nx * ny);
  const float w = scene.tank_size[0];
  const float h = scene.tank_size[1];
  const float hx = w / static_cast<float>(nx);
  const float hy = h / static_cast<float>(ny);

  for (std::size_t j = 0; j < ny; ++j) {
    const float y = (static_cast<float>(j) + 0.5f) * hy;
    for (std::size_t i = 0; i < nx; ++i) {
      const float x = (static_cast<float>(i) + 0.5f) * hx;
      const auto est = estimate_wos_at_point(scene, {x, y}, cfg, walks_per_point, seed);
      field.push_back(est.value);
    }
  }
  return field;
}

}  // namespace hwods
