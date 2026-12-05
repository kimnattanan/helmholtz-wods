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
  std::optional<uint32_t> dest_histogram_slot;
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

  const auto edge_idx =
      tile_side_co_edge(grid, source_tile, static_cast<TileSide>(best_side));
  if (!edge_idx.has_value()) {
    return TileBoundaryHit{CoEdgeExitKind::Dirichlet, std::nullopt, std::nullopt};
  }

  const CoEdge& hit_edge = grid.co_edges[*edge_idx];
  return TileBoundaryHit{CoEdgeExitKind::CoEdge, hit_edge.interface_slot,
                         hit_edge.histogram_slot};
}

bool co_edge_is_horizontal(const CoEdge& edge) {
  if (edge.kind == CoEdgeKind::InteriorHorizontal) return true;
  if (edge.kind == CoEdgeKind::InteriorVertical) return false;
  return std::fabs(edge.a[1] - edge.b[1]) <= std::fabs(edge.a[0] - edge.b[0]);
}

std::array<float, 2> tile_side_midpoint(const Tile& tile, TileSide side) {
  switch (side) {
    case TileSide::Left:
      return {tile.min[0], 0.5f * (tile.min[1] + tile.max[1])};
    case TileSide::Right:
      return {tile.max[0], 0.5f * (tile.min[1] + tile.max[1])};
    case TileSide::Bottom:
      return {0.5f * (tile.min[0] + tile.max[0]), tile.min[1]};
    case TileSide::Top:
      return {0.5f * (tile.min[0] + tile.max[0]), tile.max[1]};
  }
  return tile.center();
}

void stamp_tile_side_from_empty_op(PassAHistogram& hist, const TileGrid& grid,
                                   uint32_t row_interface_slot, TileId tile_id,
                                   TileSide from_side, const EmptyTileOperator& op,
                                   float weight_scale, float alpha) {
  const Tile& tile = grid.tiles[tile_id.value];
  for (uint32_t to_idx = 0; to_idx < kTileSideCount; ++to_idx) {
    const TileSide to_side = static_cast<TileSide>(to_idx);
    const Complex32 w = op.at(from_side, to_side) * weight_scale;
    const auto dest_edge_idx = tile_side_co_edge(grid, tile_id, to_side);
    if (dest_edge_idx.has_value()) {
      const uint32_t dest_iface = grid.co_edges[*dest_edge_idx].interface_slot;
      hist.q_at(row_interface_slot, dest_iface) =
          hist.q_at(row_interface_slot, dest_iface) + w;
    } else {
      const auto mid = tile_side_midpoint(tile, to_side);
      const float g = dirichlet_on_boundary(mid[0], mid[1], grid.tank_size[0], alpha);
      hist.b[row_interface_slot] = hist.b[row_interface_slot] + w * g;
    }
  }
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
  if (source_tile.value >= grid.tiles.size()) {
    return result;
  }

  const Tile& tile = grid.tiles[source_tile.value];
  const uint32_t kind_idx = co_edge_is_horizontal(edge) ? 1u : 0u;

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
      if (q.boundary == BoundaryKind::Dirichlet) {
        result.endpoint = p;
        result.exit = CoEdgeExitKind::Dirichlet;
        return result;
      }
      if (i == 0u) {
        result.endpoint = p;
        result.exit = CoEdgeExitKind::None;
        result.started_in_obstacle = true;
        return result;
      }
      // Still within eps of a zero-Neumann obstacle: reflect outward into water.
      const float push = cfg.eps * 2.f - q.distance;
      p = {p[0] + q.gradient[0] * push, p[1] + q.gradient[1] * push};
      continue;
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
        result.dest_histogram_slot = hit->dest_histogram_slot;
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
      result.dest_histogram_slot = hit->dest_histogram_slot;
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

EmptyTileOperator estimate_empty_tile_operator(std::array<float, 2> tile_size,
                                               const WalkConfig& cfg,
                                               uint32_t walks_per_bucket,
                                               uint32_t seed0) {
  EmptyTileOperator op;
  op.tile_size = tile_size;
  op.q.fill(Complex32::zero());
  if (walks_per_bucket == 0u || tile_size[0] <= 0.f || tile_size[1] <= 0.f) {
    return op;
  }

  const float dx = tile_size[0];
  const float dy = tile_size[1];
  const Tile tile{TileId{0}, {0.f, 0.f}, {dx, dy}, false};
  uint64_t total_steps = 0;

  for (uint32_t from_idx = 0; from_idx < kTileSideCount; ++from_idx) {
    const uint32_t kind_idx = (from_idx >= 2u) ? 1u : 0u;
    const uint32_t start_edge = from_idx & 1u;
    const TileSide from_side = static_cast<TileSide>(from_idx);
    std::array<float, 4> row_acc{0.f, 0.f, 0.f, 0.f};
    uint32_t completed_walks = 0;

    for (uint32_t w = 0; w < walks_per_bucket; ++w) {
      uint32_t seed = co_edge_walk_seed(seed0, from_idx, w);
      const float t = unit_random(seed);
      std::array<float, 2> p{};
      switch (from_side) {
        case TileSide::Left:
          p = {2.f * cfg.eps, t * dy};
          break;
        case TileSide::Right:
          p = {dx - 2.f * cfg.eps, t * dy};
          break;
        case TileSide::Bottom:
          p = {t * dx, 2.f * cfg.eps};
          break;
        case TileSide::Top:
          p = {t * dx, dy - 2.f * cfg.eps};
          break;
      }

      bool drop_start_edge = true;
      float total_weight = 1.f;
      uint32_t steps_taken = 0;

      for (uint32_t i = 0; i < cfg.max_steps; ++i) {
        if (i > 0u && drop_start_edge) {
          if (start_edge_distance(p, tile, kind_idx, start_edge) > 2.5f * cfg.eps) {
            drop_start_edge = false;
          }
        }

        const std::array<float, 4> side_dist{
            p[0],
            dx - p[0],
            p[1],
            dy - p[1],
        };
        uint32_t best_side = 4u;
        float best_dist = std::numeric_limits<float>::infinity();
        for (uint32_t side = 0; side < kTileSideCount; ++side) {
          if (drop_start_edge && side == from_idx) continue;
          if (side_dist[side] < best_dist) {
            best_dist = side_dist[side];
            best_side = side;
          }
        }

        if (best_side < kTileSideCount && best_dist <= cfg.eps) {
          row_acc[best_side] += total_weight;
          ++completed_walks;
          break;
        }

        const float radius = std::min(best_dist, cfg.radius_cap);
        const auto weight = step_weight(cfg, radius);
        if (!weight) break;

        const auto dir =
            sample_co_edge_direction(seed, kind_idx, start_edge, drop_start_edge);
        p = {p[0] + dir[0] * radius, p[1] + dir[1] * radius};
        total_weight *= *weight;
        steps_taken = i + 1u;

        const std::array<float, 4> to_dist{
            p[0],
            dx - p[0],
            p[1],
            dy - p[1],
        };
        uint32_t hit_side = 4u;
        float hit_dist = std::numeric_limits<float>::infinity();
        for (uint32_t side = 0; side < kTileSideCount; ++side) {
          if (drop_start_edge && side == from_idx) continue;
          if (to_dist[side] < hit_dist) {
            hit_dist = to_dist[side];
            hit_side = side;
          }
        }
        if (hit_side < kTileSideCount && hit_dist <= cfg.eps) {
          row_acc[hit_side] += total_weight;
          ++completed_walks;
          break;
        }
      }
      total_steps += steps_taken;
    }

    if (completed_walks > 0u) {
      const float inv = 1.f / static_cast<float>(completed_walks);
      for (uint32_t to_idx = 0; to_idx < kTileSideCount; ++to_idx) {
        op.at(from_side, static_cast<TileSide>(to_idx)).re = row_acc[to_idx] * inv;
      }
    }
  }

  // Enforce exact reflection symmetry of the empty rectangle [0, dx] x [0, dy]
  // (Left<->Right and Bottom<->Top) to eliminate Monte Carlo drift across tile chains.
  const Complex32 lr_self = (op.at(TileSide::Left, TileSide::Left) +
                             op.at(TileSide::Right, TileSide::Right)) *
                            0.5f;
  const Complex32 lr_opp = (op.at(TileSide::Left, TileSide::Right) +
                            op.at(TileSide::Right, TileSide::Left)) *
                           0.5f;
  const Complex32 lr_adj =
      (op.at(TileSide::Left, TileSide::Bottom) + op.at(TileSide::Left, TileSide::Top) +
       op.at(TileSide::Right, TileSide::Bottom) + op.at(TileSide::Right, TileSide::Top)) *
      0.25f;
  const Complex32 bt_self = (op.at(TileSide::Bottom, TileSide::Bottom) +
                             op.at(TileSide::Top, TileSide::Top)) *
                            0.5f;
  const Complex32 bt_opp = (op.at(TileSide::Bottom, TileSide::Top) +
                            op.at(TileSide::Top, TileSide::Bottom)) *
                           0.5f;
  const Complex32 bt_adj =
      (op.at(TileSide::Bottom, TileSide::Left) + op.at(TileSide::Bottom, TileSide::Right) +
       op.at(TileSide::Top, TileSide::Left) + op.at(TileSide::Top, TileSide::Right)) *
      0.25f;

  op.at(TileSide::Left, TileSide::Left) = lr_self;
  op.at(TileSide::Right, TileSide::Right) = lr_self;
  op.at(TileSide::Left, TileSide::Right) = lr_opp;
  op.at(TileSide::Right, TileSide::Left) = lr_opp;
  op.at(TileSide::Left, TileSide::Bottom) = lr_adj;
  op.at(TileSide::Left, TileSide::Top) = lr_adj;
  op.at(TileSide::Right, TileSide::Bottom) = lr_adj;
  op.at(TileSide::Right, TileSide::Top) = lr_adj;

  op.at(TileSide::Bottom, TileSide::Bottom) = bt_self;
  op.at(TileSide::Top, TileSide::Top) = bt_self;
  op.at(TileSide::Bottom, TileSide::Top) = bt_opp;
  op.at(TileSide::Top, TileSide::Bottom) = bt_opp;
  op.at(TileSide::Bottom, TileSide::Left) = bt_adj;
  op.at(TileSide::Bottom, TileSide::Right) = bt_adj;
  op.at(TileSide::Top, TileSide::Left) = bt_adj;
  op.at(TileSide::Top, TileSide::Right) = bt_adj;

  op.mean_steps = static_cast<float>(total_steps) /
                  static_cast<float>(static_cast<uint64_t>(kTileSideCount) * walks_per_bucket);
  return op;
}

void stamp_empty_operator(PassAHistogram& hist, const TileGrid& grid,
                          const EmptyTileOperator& op, float alpha) {
  const uint32_t n = grid.interface_slots;
  if (n == 0u) return;
  if (hist.slot_count != n || hist.q.size() != static_cast<std::size_t>(n) * n ||
      hist.b.size() != n) {
    hist.slot_count = n;
    hist.q.assign(static_cast<std::size_t>(n) * n, Complex32::zero());
    hist.b.assign(n, Complex32::zero());
  }

  for (const CoEdge& edge : grid.co_edges) {
    if (edge.histogram_slot.has_value()) continue;
    const uint32_t row = edge.interface_slot;
    for (uint32_t t = 0; t < n; ++t) hist.q_at(row, t) = Complex32::zero();
    hist.b[row] = Complex32::zero();

    const bool is_horiz = co_edge_is_horizontal(edge);
    const TileSide side_lo = is_horiz ? TileSide::Top : TileSide::Right;
    const TileSide side_hi = is_horiz ? TileSide::Bottom : TileSide::Left;

    stamp_tile_side_from_empty_op(hist, grid, row, edge.left_or_bottom, side_lo, op, 0.5f,
                                   alpha);
    stamp_tile_side_from_empty_op(hist, grid, row, edge.right_or_top, side_hi, op, 0.5f,
                                   alpha);
  }
}

PassAHistogram build_pass_a_interface_histogram(
    const SceneSdf& scene, const TileGrid& grid, const WalkConfig& cfg,
    uint32_t walks_per_bucket, uint32_t seed0,
    const EmptyTileOperator* cached_empty_op, float* out_mean_steps) {
  PassAHistogram hist;
  const uint32_t n = grid.interface_slots;
  hist.slot_count = n;
  hist.q.assign(static_cast<std::size_t>(n) * n, Complex32::zero());
  hist.b.assign(n, Complex32::zero());
  if (out_mean_steps) *out_mean_steps = 0.f;
  if (n == 0u || walks_per_bucket == 0u) return hist;

  const EmptyTileOperator local_empty =
      cached_empty_op
          ? *cached_empty_op
          : estimate_empty_tile_operator(empty_operator_tile_size(grid), cfg,
                                         walks_per_bucket, seed0 + 900000u);
  stamp_empty_operator(hist, grid, local_empty, cfg.alpha);

  uint64_t total_steps = 0;
  uint64_t total_walks = 0;

  for (const CoEdge& edge : grid.co_edges) {
    if (!edge.histogram_slot.has_value()) continue;
    const uint32_t row = edge.interface_slot;
    const uint32_t h_slot = *edge.histogram_slot;
    const bool is_horiz = co_edge_is_horizontal(edge);
    const std::array<TileId, 2> side_tiles{edge.left_or_bottom, edge.right_or_top};
    const std::array<TileSide, 2> local_sides{
        is_horiz ? TileSide::Top : TileSide::Right,
        is_horiz ? TileSide::Bottom : TileSide::Left,
    };

    std::array<std::vector<Complex32>, 2> side_q;
    std::array<Complex32, 2> side_b{Complex32::zero(), Complex32::zero()};
    std::array<bool, 2> side_valid{false, false};
    std::array<bool, 2> side_is_empty{false, false};

    for (uint32_t s_idx = 0; s_idx < 2u; ++s_idx) {
      const TileId tid = side_tiles[s_idx];
      if (!grid.tiles[tid.value].touches_obstacle) {
        side_is_empty[s_idx] = true;
        side_valid[s_idx] = true;
        continue;
      }

      side_q[s_idx].assign(n, Complex32::zero());
      uint32_t completed_walks = 0;
      for (uint32_t w = 0; w < walks_per_bucket; ++w) {
        uint32_t walk_seed =
            co_edge_walk_seed(seed0 + s_idx * 100000u, h_slot, w);
        const CoEdgeWalkResult res =
            walk_from_co_edge(scene, grid, edge, tid, cfg, walk_seed);
        total_steps += res.steps_taken;
        ++total_walks;
        if (res.started_in_obstacle) continue;

        if (res.exit == CoEdgeExitKind::CoEdge && res.dest_slot.has_value()) {
          side_q[s_idx][*res.dest_slot].re += res.total_weight;
          ++completed_walks;
        } else if (res.exit == CoEdgeExitKind::Dirichlet) {
          const float u_b = dirichlet_on_boundary(
              res.endpoint[0], res.endpoint[1], scene.tank_size[0], cfg.alpha);
          side_b[s_idx].re += res.total_weight * u_b;
          ++completed_walks;
        }
      }
      if (completed_walks > 0u) {
        const float inv = 1.f / static_cast<float>(completed_walks);
        for (uint32_t t = 0; t < n; ++t) side_q[s_idx][t] = side_q[s_idx][t] * inv;
        side_b[s_idx] = side_b[s_idx] * inv;
        side_valid[s_idx] = true;
      }
    }

    const uint32_t valid_count =
        (side_valid[0] ? 1u : 0u) + (side_valid[1] ? 1u : 0u);
    if (valid_count == 0u) continue;
    const float side_weight = 1.f / static_cast<float>(valid_count);

    for (uint32_t s_idx = 0; s_idx < 2u; ++s_idx) {
      if (!side_valid[s_idx]) continue;
      if (side_is_empty[s_idx]) {
        stamp_tile_side_from_empty_op(hist, grid, row, side_tiles[s_idx],
                                       local_sides[s_idx], local_empty, side_weight,
                                       cfg.alpha);
      } else {
        for (uint32_t t = 0; t < n; ++t) {
          hist.q_at(row, t) = hist.q_at(row, t) + side_q[s_idx][t] * side_weight;
        }
        hist.b[row] = hist.b[row] + side_b[s_idx] * side_weight;
      }
    }
  }

  if (out_mean_steps) {
    *out_mean_steps =
        total_walks > 0u
            ? static_cast<float>(total_steps) / static_cast<float>(total_walks)
            : local_empty.mean_steps;
  }
  return hist;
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

      if (res.exit == CoEdgeExitKind::CoEdge && res.dest_histogram_slot.has_value()) {
        hist.q_at(s, *res.dest_histogram_slot).re += res.total_weight * inv_walks;
      } else if (res.exit == CoEdgeExitKind::Dirichlet) {
        const float u_b = dirichlet_on_boundary(
            res.endpoint[0], res.endpoint[1], scene.tank_size[0], cfg.alpha);
        hist.b[s].re += res.total_weight * u_b * inv_walks;
      }
    }
  }

  return hist;
}

PassAHistogram build_pass_a_unique_interface_histogram(
    const SceneSdf& scene, const TileGrid& grid, const WalkConfig& cfg,
    uint32_t walks_per_bucket, uint32_t seed0) {
  PassAHistogram hist;
  hist.slot_count = grid.interface_slots;
  hist.q.assign(static_cast<std::size_t>(hist.slot_count) * hist.slot_count,
                Complex32::zero());
  hist.b.assign(hist.slot_count, Complex32::zero());
  if (grid.histogram_slots == 0u || walks_per_bucket == 0u) return hist;

  const float inv_walks = 1.f / static_cast<float>(walks_per_bucket);
  for (const CoEdge& edge : grid.co_edges) {
    if (!edge.histogram_slot.has_value()) continue;
    const uint32_t seed_slot = *edge.histogram_slot;
    const uint32_t s = edge.interface_slot;
    if (s >= hist.slot_count) continue;
    const TileId source_tile = source_tile_for_co_edge(grid, edge);

    for (uint32_t w = 0; w < walks_per_bucket; ++w) {
      uint32_t walk_seed = co_edge_walk_seed(seed0, seed_slot, w);
      const CoEdgeWalkResult res =
          walk_from_co_edge(scene, grid, edge, source_tile, cfg, walk_seed);

      if (res.exit == CoEdgeExitKind::CoEdge && res.dest_slot.has_value() &&
          *res.dest_slot < hist.slot_count) {
        hist.q_at(s, *res.dest_slot).re += res.total_weight * inv_walks;
      } else if (res.exit == CoEdgeExitKind::Dirichlet) {
        const float u_b = dirichlet_on_boundary(
            res.endpoint[0], res.endpoint[1], scene.tank_size[0], cfg.alpha);
        hist.b[s].re += res.total_weight * u_b * inv_walks;
      }
    }
  }
  return hist;
}

WosEstimate estimate_wos_at_point(const SceneSdf& scene, std::array<float, 2> p,
                                  const WalkConfig& cfg, uint32_t walks,
                                  uint32_t& seed, uint64_t* out_total_steps) {
  WosEstimate est;
  if (walks == 0) return est;

  if (scene.obstacle_distance(p) <= 0.f) {
    return est;
  }

  float acc = 0.f;
  uint32_t valid_walks = 0;

  for (uint32_t w = 0; w < walks; ++w) {
    const auto walk = walk_until_boundary(scene, p, cfg, seed);
    if (out_total_steps) *out_total_steps += walk.steps.size();
    if (walk.terminated_on == BoundaryKind::Dirichlet ||
        scene.tank_wall_distance(walk.endpoint) <= cfg.eps * 2.f) {
      const float u_b = dirichlet_on_boundary(
          walk.endpoint[0], walk.endpoint[1], scene.tank_size[0], cfg.alpha);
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
                                         uint32_t seed,
                                         float* out_mean_steps) {
  std::vector<Complex32> field;
  field.reserve(nx * ny);
  const float w = scene.tank_size[0];
  const float h = scene.tank_size[1];
  const float hx = w / static_cast<float>(nx);
  const float hy = h / static_cast<float>(ny);
  uint64_t total_steps = 0;
  uint64_t total_walks = 0;

  for (std::size_t j = 0; j < ny; ++j) {
    const float y = (static_cast<float>(j) + 0.5f) * hy;
    for (std::size_t i = 0; i < nx; ++i) {
      const float x = (static_cast<float>(i) + 0.5f) * hx;
      if (scene.obstacle_distance({x, y}) > 0.f) {
        total_walks += walks_per_point;
      }
      const auto est =
          estimate_wos_at_point(scene, {x, y}, cfg, walks_per_point, seed, &total_steps);
      field.push_back(est.value);
    }
  }
  if (out_mean_steps) {
    *out_mean_steps =
        total_walks > 0u
            ? static_cast<float>(total_steps) / static_cast<float>(total_walks)
            : 0.f;
  }
  return field;
}

}  // namespace hwods
