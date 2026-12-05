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
  float alpha = 1.f;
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
  None,       // failed J0, max_steps, or started inside an obstacle
  CoEdge,     // exited through an interior co-edge (dest_slot = interface_slot)
  Dirichlet,  // exited through an outer Dirichlet tank wall
};

struct CoEdgeWalkResult {
  std::array<float, 2> endpoint{0.f, 0.f};
  float total_weight = 1.f;
  CoEdgeExitKind exit = CoEdgeExitKind::None;
  /// Destination `interface_slot` (0..N-1) whenever `exit == CoEdgeExitKind::CoEdge`.
  std::optional<uint32_t> dest_slot;
  /// Destination unique `histogram_slot` if the hit co-edge touches an obstacle, else nullopt.
  std::optional<uint32_t> dest_histogram_slot;
  uint32_t steps_taken = 0;
  bool started_in_obstacle = false;
};

/// 4×4 shared empty-tile operator Q_empty[from_side, to_side] indexed by TileSide
/// (0: Left, 1: Right, 2: Bottom, 3: Top) for one representative empty rectangle `[0, dx] × [0, dy]`.
struct EmptyTileOperator {
  std::array<float, 2> tile_size{0.f, 0.f};
  std::array<Complex32, 16> q{};
  float mean_steps = 0.f;

  Complex32& at(TileSide from, TileSide to) {
    return q[static_cast<std::size_t>(from) * 4u + static_cast<std::size_t>(to)];
  }
  Complex32 at(TileSide from, TileSide to) const {
    return q[static_cast<std::size_t>(from) * 4u + static_cast<std::size_t>(to)];
  }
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
/// Hitting any interior co-edge (including SharedEmpty) returns CoEdgeExitKind::CoEdge with
/// `dest_slot = hit_edge.interface_slot` and `dest_histogram_slot = hit_edge.histogram_slot`.
CoEdgeWalkResult walk_from_co_edge(const SceneSdf& scene, const TileGrid& grid,
                                   const CoEdge& edge, TileId source_tile,
                                   const WalkConfig& cfg, uint32_t& seed);

CoEdgeWalkResult walk_from_co_edge(const SceneSdf& scene, const TileGrid& grid,
                                   const CoEdge& edge, const WalkConfig& cfg,
                                   uint32_t& seed);

/// Estimate the 4×4 shared empty-tile operator Q_empty[from_side, to_side] on one
/// representative empty rectangle `[0, dx] × [0, dy]` with no SDF obstacles.
EmptyTileOperator estimate_empty_tile_operator(std::array<float, 2> tile_size,
                                               const WalkConfig& cfg,
                                               uint32_t walks_per_bucket,
                                               uint32_t seed0);

/// Stamp all SharedEmpty co-edge rows of `hist` (size N × N, N = grid.interface_slots)
/// from `op` using Dirichlet scale `alpha`. Idempotent (clears each empty row before stamping).
void stamp_empty_operator(PassAHistogram& hist, const TileGrid& grid,
                          const EmptyTileOperator& op, float alpha = 1.f);

/// Week 4 full N × N (N = grid.interface_slots) CPU Pass A reference:
/// combines unique obstacle-side walks with the shared empty-tile operator `Q_empty`.
PassAHistogram build_pass_a_interface_histogram(
    const SceneSdf& scene, const TileGrid& grid, const WalkConfig& cfg,
    uint32_t walks_per_bucket, uint32_t seed0,
    const EmptyTileOperator* cached_empty_op = nullptr,
    float* out_mean_steps = nullptr);

/// Week 3 compact S_obs × S_obs CPU Pass A reference (obstacle-touching histogram_slots only).
PassAHistogram build_pass_a_histogram(const SceneSdf& scene, const TileGrid& grid,
                                      const WalkConfig& cfg,
                                      uint32_t walks_per_bucket, uint32_t seed0);

/// Unique obstacle rows only, indexed by `interface_slot`. Empty rows stay zero.
/// Matches `shaders/pass_a.comp` option B (`N × (N+1)`, no `Q_empty` stamp).
PassAHistogram build_pass_a_unique_interface_histogram(
    const SceneSdf& scene, const TileGrid& grid, const WalkConfig& cfg,
    uint32_t walks_per_bucket, uint32_t seed0);

/// Multi-walk estimator at a single point `p`.
WosEstimate estimate_wos_at_point(const SceneSdf& scene, std::array<float, 2> p,
                                  const WalkConfig& cfg, uint32_t walks,
                                  uint32_t& seed, uint64_t* out_total_steps = nullptr);

/// Sample the Walk on Stars estimator over a regular nx × ny grid.
std::vector<Complex32> estimate_wos_field(const SceneSdf& scene,
                                         std::size_t nx, std::size_t ny,
                                         const WalkConfig& cfg,
                                         uint32_t walks_per_point,
                                         uint32_t seed,
                                         float* out_mean_steps = nullptr);

}  // namespace hwods
