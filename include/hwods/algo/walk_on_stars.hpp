#pragma once

#include "hwods/algo/sdf.hpp"
#include "hwods/algo/tiles.hpp"
#include "hwods/eval/fdm.hpp"

#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

namespace hwods {

struct WalkConfig {
  float k = 0.f;
  uint32_t max_steps = 64;
  float eps = 1e-4f;
  bool helmholtz = false;
  float radius_cap = std::numeric_limits<float>::infinity();
};

struct WalkStep {
  std::array<float, 2> from{0, 0};
  std::array<float, 2> to{0, 0};
  float radius = 0.f;
  float weight = 1.f;
  std::optional<BoundaryKind> hit_boundary;
};

struct WalkResult {
  std::vector<WalkStep> steps;
  std::array<float, 2> endpoint{0, 0};
  float total_weight = 1.f;
  std::optional<BoundaryKind> terminated_on;
};

struct WosEstimate {
  Complex32 value{0.f, 0.f};
  uint32_t walks_completed = 0;
};

enum class CoEdgeExitKind {
  None,       // failed J0, max_steps, started in obstacle, or reached an empty tile edge
  CoEdge,     // exited through a slotted co-edge (dest_slot populated)
  Dirichlet,  // exited through an outer Dirichlet tank wall
};

struct CoEdgeWalkResult {
  std::array<float, 2> endpoint{0.f, 0.f};
  float total_weight = 1.f;
  CoEdgeExitKind exit = CoEdgeExitKind::None;
  std::optional<uint32_t> dest_slot;
  uint32_t steps_taken = 0;
};

struct PassAHistogram {
  uint32_t slot_count = 0;
  /// Dense slot_count × slot_count transition matrix Q (row-major: Q[s * slot_count + t]).
  std::vector<Complex32> q;
  /// Length slot_count Dirichlet boundary vector b[s].
  std::vector<Complex32> b;

  Complex32& q_at(uint32_t s, uint32_t t) {
    return q[static_cast<std::size_t>(s) * slot_count + t];
  }
  Complex32 q_at(uint32_t s, uint32_t t) const {
    return q[static_cast<std::size_t>(s) * slot_count + t];
  }
};

std::array<float, 2> sample_direction(uint32_t& seed);

std::optional<WalkStep> walk_step(const SceneSdf& scene, std::array<float, 2> p,
                                  const WalkConfig& cfg, uint32_t& seed);

WalkResult walk_until_boundary(const SceneSdf& scene, std::array<float, 2> p,
                               const WalkConfig& cfg, uint32_t& seed);

/// Pick the source tile adjacent to a slotted co-edge (prefers left_or_bottom when it touches an obstacle).
TileId source_tile_for_co_edge(const TileGrid& grid, const CoEdge& edge);

/// Derive the per-walk LCG seed for (slot, walk_index) from seed0.
uint32_t co_edge_walk_seed(uint32_t seed0, uint32_t slot, uint32_t walk_index);

/// Single Pass A walk starting at a uniform sample on `edge` inside `source_tile`.
/// Mirrors pass_a.comp: half-turn first step while `drop_start_edge` is set, and
/// empty (unslotted) tile edge exits terminate with CoEdgeExitKind::None (adding nothing).
CoEdgeWalkResult walk_from_co_edge(const SceneSdf& scene, const TileGrid& grid,
                                   const CoEdge& edge, TileId source_tile,
                                   const WalkConfig& cfg, uint32_t& seed);

CoEdgeWalkResult walk_from_co_edge(const SceneSdf& scene, const TileGrid& grid,
                                   const CoEdge& edge, const WalkConfig& cfg,
                                   uint32_t& seed);

/// CPU Pass A reference: accumulate Q[s, t] and b[s] across all slotted co-edges.
PassAHistogram build_pass_a_histogram(const SceneSdf& scene, const TileGrid& grid,
                                      const WalkConfig& cfg,
                                      uint32_t walks_per_bucket, uint32_t seed0);

/// Multi-walk estimator at a single point `p`.
WosEstimate estimate_wos_at_point(const SceneSdf& scene, std::array<float, 2> p,
                                  const WalkConfig& cfg, uint32_t walks,
                                  uint32_t& seed);

/// Sample the Walk on Stars estimator over a regular nx × ny grid.
std::vector<Complex32> estimate_wos_field(const SceneSdf& scene,
                                         std::size_t nx, std::size_t ny,
                                         const WalkConfig& cfg,
                                         uint32_t walks_per_point,
                                         uint32_t seed);

}  // namespace hwods
