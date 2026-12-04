#include "hwods/algo/pass_b.hpp"
#include "hwods/algo/pass_c.hpp"
#include "hwods/algo/sdf.hpp"
#include "hwods/algo/tiles.hpp"
#include "hwods/algo/walk_on_stars.hpp"
#include "hwods/algo/weight.hpp"
#include "hwods/eval/fdm.hpp"
#include "hwods/eval/laplace.hpp"
#include "hwods/eval/rmse.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>

namespace {

int fails = 0;

void expect(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    ++fails;
  }
}

}  // namespace

int main() {
  {
    const auto node = hwods::SdfNode::circle({0.5f, 0.5f}, 0.1f);
    expect(std::fabs(node.signed_distance({0.5f, 0.5f}) + 0.1f) < 1e-5f, "circle center");
    expect(std::fabs(node.signed_distance({0.5f, 0.7f}) - 0.1f) < 1e-5f, "circle rim");
  }
  {
    const auto scene = hwods::SceneSdf::empty_tank(1.f, 1.f);
    expect(scene.domain_distance({0.5f, 0.5f}) > 0.4f, "empty tank center");
    expect(scene.domain_distance({-0.1f, 0.5f}) < 0.f, "outside tank");
  }
  {
    auto scene = hwods::SceneSdf::empty_tank(1.f, 1.f);
    scene.obstacles.push_back(hwods::SdfNode::circle({0.5f, 0.5f}, 0.1f));
    expect(scene.domain_distance({0.5f, 0.5f}) < 0.f, "obstacle carves water");
    expect(scene.domain_distance({0.5f, 0.8f}) > 0.f, "water outside obstacle");
  }
  {
    const auto grid =
        hwods::TileGrid::build({1.f, 1.f}, 4, 4, [](auto, auto) { return false; });
    expect(grid.tiles.size() == 16, "tile count");
    expect(grid.histogram_slots == 0, "shared empty hist");
    expect(grid.interface_slots == 24, "4x4 empty has 24 co-edges");
    const auto dxdy = hwods::empty_operator_tile_size(grid);
    expect(std::fabs(dxdy[0] - 0.25f) < 1e-6f && std::fabs(dxdy[1] - 0.25f) < 1e-6f,
           "empty operator tile is W/nx by H/ny");
  }
  {
    const auto grid =
        hwods::TileGrid::build({1.f, 1.f}, 2, 2, [](auto, auto) { return false; });
    expect(grid.histogram_slots == 0, "empty 2x2 has no unique hist slots");
    expect(grid.interface_slots == 4, "empty 2x2 has 4 interface slots");
    expect(grid.co_edges.size() == 4 && grid.co_edges[0].interface_slot == 0 &&
               grid.co_edges[3].interface_slot == 3,
           "interface_slot is dense 0..N-1");
    expect(static_cast<uint32_t>(hwods::TileSide::Left) == 0u &&
               static_cast<uint32_t>(hwods::TileSide::Right) == 1u &&
               static_cast<uint32_t>(hwods::TileSide::Bottom) == 2u &&
               static_cast<uint32_t>(hwods::TileSide::Top) == 3u &&
               hwods::kTileSideCount == 4u,
           "TileSide order is left, right, bottom, top");
  }
  {
    expect(std::fabs(hwods::dirichlet_on_boundary(0.f, 0.3f, 1.f) - 1.f) < 1e-6f,
           "alpha 1 left wall");
    expect(std::fabs(hwods::dirichlet_on_boundary(0.f, 0.3f, 1.f, 0.5f) - 0.5f) < 1e-6f,
           "alpha 0.5 left wall");
    expect(std::fabs(hwods::dirichlet_on_boundary(1.f, 0.3f, 1.f, 0.5f)) < 1e-6f,
           "alpha 0.5 right wall stays 0");
  }
  {
    const auto grid = hwods::TileGrid::build({1.f, 1.f}, 4, 4, [](auto min, auto max) {
      return min[0] >= 0.25f && max[0] <= 0.5f && min[1] >= 0.25f && max[1] <= 0.5f;
    });
    expect(grid.histogram_slots > 0, "obstacle hist slots");
  }
  {
    expect(std::fabs(hwods::bessel_j0(0.f) - 1.f) < 1e-6f, "J0(0)");
    expect(hwods::helmholtz_step_weight(1.f, 0.f).value_or(0.f) == 1.f, "weight at 0");
    expect(!hwods::helmholtz_step_weight(1.f, 2.4048255f).has_value(), "reject J0 root");
  }
  {
    const auto scene = hwods::SceneSdf::empty_tank(1.f, 1.f);
    hwods::WalkConfig cfg;
    cfg.max_steps = 32;
    cfg.radius_cap = 0.5f;
    uint32_t seed = 1;
    const auto result = hwods::walk_until_boundary(scene, {0.5f, 0.5f}, cfg, seed);
    expect(!result.steps.empty(), "walk has steps");
    expect(scene.tank_wall_distance(result.endpoint) < 0.05f, "walk reaches wall");
  }
  {
    expect(std::fabs(hwods::analytical_laplace_empty_tank(0.f, 0.3f, 1.f) - 1.f) < 1e-6f,
           "laplace left");
    expect(std::fabs(hwods::analytical_laplace_empty_tank(1.f, 0.7f, 1.f)) < 1e-6f,
           "laplace right");
  }
  {
    const std::vector<float> a{1.f, 2.f, 3.f};
    expect(hwods::relative_rmse(a, a) < 1e-7f, "rmse identical");
  }
  {
    auto grid = hwods::FdmGrid::zeros(32, 32, {1.f, 1.f}, 0.f);
    hwods::solve_helmholtz_fdm(grid);
    std::vector<float> approx;
    std::vector<float> ref;
    approx.reserve(grid.nx * grid.ny);
    ref.reserve(grid.nx * grid.ny);
    for (std::size_t j = 0; j < grid.ny; ++j) {
      for (std::size_t i = 0; i < grid.nx; ++i) {
        const float x = (static_cast<float>(i) + 0.5f) / static_cast<float>(grid.nx);
        const float y = (static_cast<float>(j) + 0.5f) / static_cast<float>(grid.ny);
        approx.push_back(grid.values[grid.idx(i, j)].re);
        ref.push_back(hwods::analytical_laplace_empty_tank(x, y, 1.f));
      }
    }
    const float rmse = hwods::relative_rmse(approx, ref);
    expect(rmse < 0.01f, "FDM k=0 matches analytical laplace <= 1%");
  }
  {
    const auto scene = hwods::make_example_scene(1.f, 1.f);
    auto grid = hwods::FdmGrid::zeros(32, 32, {1.f, 1.f}, 2.f);
    hwods::solve_helmholtz_fdm(grid, &scene);
    float max_abs = 0.f;
    for (const auto& v : grid.values) {
      max_abs = std::max(max_abs, std::fabs(v.re));
      max_abs = std::max(max_abs, std::fabs(v.im));
    }
    expect(max_abs < 10.f, "FDM example scene stays bounded");
    expect(scene.obstacle_distance({0.3f, 0.5f}) < 0.f, "bitten circle interior is solid");
    expect(scene.obstacle_distance({0.8f, 0.72f}) < 0.f, "box interior is solid");
    expect(scene.obstacle_distance({0.7f, 0.12f}) < 0.f, "rounded box interior is solid");
    // Inside the small circle and inside the cutter: the bite opens to the tank.
    expect(scene.obstacle_distance({0.24f, 0.44f}) > 0.f, "circle bite is open water");
    const float hx = 1.f / 32.f;
    const float x = (9.f + 0.5f) * hx;
    const float y = (15.f + 0.5f) * hx;
    expect(scene.obstacle_distance({x, y}) < 0.f, "solid cell inside bitten circle");
    expect(std::fabs(grid.values[grid.idx(9, 15)].re) < 1e-4f, "FDM solid cell is 0");
  }
  {
    const auto scene = hwods::make_example_scene(1.f, 1.f);

    hwods::WalkConfig cfg;
    cfg.k = 1.0f;
    cfg.helmholtz = true;
    cfg.max_steps = 32;
    cfg.radius_cap = 0.2f;
    uint32_t seed = 42;

    const auto est_inside = hwods::estimate_wos_at_point(scene, {0.25f, 0.55f}, cfg, 64, seed);
    expect(est_inside.value.re == 0.f, "WoS inside obstacle is 0");

    const auto est_water = hwods::estimate_wos_at_point(scene, {0.10f, 0.50f}, cfg, 64, seed);
    expect(est_water.value.re > 0.5f && est_water.value.re < 1.1f, "WoS near left wall ~0.9");
  }
  {
    // Co-edge walker & Pass A histogram on 2x1 empty tank (Laplace, k = 0)
    const auto scene = hwods::SceneSdf::empty_tank(1.f, 1.f);
    const auto grid =
        hwods::TileGrid::build({1.f, 1.f}, 2, 1, [](auto, auto) { return true; });
    expect(grid.histogram_slots == 1, "2x1 grid has 1 interior co-edge");

    hwods::WalkConfig cfg;
    cfg.k = 0.f;
    cfg.helmholtz = false;
    cfg.eps = 1e-4f;
    cfg.max_steps = 256;
    cfg.radius_cap = 0.02f;

    const uint32_t walks = 1024;
    const auto hist = hwods::build_pass_a_histogram(scene, grid, cfg, walks, 7u);
    expect(hist.slot_count == 1, "Pass A histogram slot count");
    expect(hist.q.size() == 1 && hist.b.size() == 1, "Pass A histogram sizes");
    expect(hist.q_at(0, 0).re >= 0.f && hist.q_at(0, 0).re < 1.f,
           "2x1 self-return prob in [0, 1)");
    expect(hist.q_at(0, 0).im == 0.f && hist.b[0].im == 0.f,
           "real Dirichlet keeps imag 0");

    // On x = 0.5, u = 1 - x = 0.5; with small radius_cap the half-turn bias is tiny.
    const float u_est = hist.b[0].re / (1.f - hist.q_at(0, 0).re);
    expect(std::fabs(u_est - 0.5f) < 0.05f, "2x1 Laplace co-edge identity ~0.5");

    const auto pb_2x1 = hwods::solve_pass_b(hist);
    expect(pb_2x1.ok && pb_2x1.interface_values.size() == 1, "2x1 Pass B ok");
    expect(std::fabs(pb_2x1.interface_values[0].re - u_est) < 1e-5f,
           "2x1 Pass B matches scalar b/(1-Q)");

    // Verify walking from both sides (start_edge=1 left tile, start_edge=0 right tile)
    hwods::WalkConfig side_cfg = cfg;
    side_cfg.radius_cap = 0.15f;
    uint32_t s_left = hwods::co_edge_walk_seed(101u, 0u, 0u);
    uint32_t s_right = hwods::co_edge_walk_seed(202u, 0u, 0u);
    const auto w_left = hwods::walk_from_co_edge(
        scene, grid, grid.co_edges[0], grid.co_edges[0].left_or_bottom, side_cfg, s_left);
    const auto w_right = hwods::walk_from_co_edge(
        scene, grid, grid.co_edges[0], grid.co_edges[0].right_or_top, side_cfg, s_right);
    expect(w_left.exit != hwods::CoEdgeExitKind::None, "walk into left tile exits");
    expect(w_right.exit != hwods::CoEdgeExitKind::None, "walk into right tile exits");
    expect(w_left.endpoint[0] <= 0.5f + side_cfg.eps * 4.f, "left-tile walk stays in left tile");
    expect(w_right.endpoint[0] >= 0.5f - side_cfg.eps * 4.f, "right-tile walk stays in right tile");
  }
  {
    // Empty tile edge rule: reaching an unslotted SharedEmpty edge returns None (adds nothing)
    const auto scene = hwods::SceneSdf::empty_tank(1.f, 1.f);
    // Only tile (3, 2) touches an obstacle -> tile (3, 1) has top slotted, right tank wall,
    // and left + bottom SharedEmpty.
    const auto grid = hwods::TileGrid::build({1.f, 1.f}, 4, 4, [](auto min, auto max) {
      return min[0] >= 0.74f && max[0] <= 1.01f && min[1] >= 0.49f && max[1] <= 0.76f;
    });

    // Find horizontal co-edge between (3, 1) [id 7] and (3, 2) [id 11]
    const hwods::CoEdge* target_edge = nullptr;
    for (const auto& e : grid.co_edges) {
      if (e.left_or_bottom.value == 7u && e.right_or_top.value == 11u) {
        target_edge = &e;
        break;
      }
    }
    expect(target_edge != nullptr && target_edge->histogram_slot.has_value(),
           "slotted edge bordering empty tile found");

    hwods::WalkConfig cfg;
    cfg.k = 0.f;
    cfg.helmholtz = false;
    cfg.eps = 1e-4f;
    cfg.max_steps = 64;
    cfg.radius_cap = 0.15f;

    uint32_t empty_exits = 0;
    uint32_t invalid_slots = 0;
    for (uint32_t w = 0; w < 128; ++w) {
      uint32_t s = hwods::co_edge_walk_seed(13u, *target_edge->histogram_slot, w);
      const auto res = hwods::walk_from_co_edge(
          scene, grid, *target_edge, target_edge->left_or_bottom, cfg, s);
      if (res.exit == hwods::CoEdgeExitKind::None) {
        ++empty_exits;
        if (res.dest_slot.has_value()) ++invalid_slots;
      } else if (res.exit == hwods::CoEdgeExitKind::CoEdge) {
        if (!res.dest_slot.has_value() || *res.dest_slot >= grid.histogram_slots) {
          ++invalid_slots;
        }
      }
    }
    expect(empty_exits > 0, "walks reaching SharedEmpty edges terminate with None");
    expect(invalid_slots == 0, "no invalid dest_slot on empty edge exits");
  }
  {
    // Pass A histogram on week 3 circle+box scene (4x4, k=2, Helmholtz)
    const auto scene = hwods::make_circle_box_scene(1.f, 1.f);
    const auto grid = hwods::TileGrid::build({1.f, 1.f}, 4, 4, [&](auto min, auto max) {
      const std::array<float, 2> c{0.5f * (min[0] + max[0]), 0.5f * (min[1] + max[1])};
      const float half_diag = 0.5f * std::hypot(max[0] - min[0], max[1] - min[1]);
      return scene.obstacle_distance(c) <= half_diag;
    });
    expect(grid.histogram_slots > 0, "circle+box 4x4 has slotted co-edges");

    hwods::WalkConfig cfg;
    cfg.k = 2.f;
    cfg.helmholtz = true;
    cfg.eps = 1e-4f;
    cfg.max_steps = 64;
    cfg.radius_cap = 0.15f;

    const auto hist1 = hwods::build_pass_a_histogram(scene, grid, cfg, 64, 42u);
    const auto hist2 = hwods::build_pass_a_histogram(scene, grid, cfg, 64, 42u);

    expect(hist1.slot_count == grid.histogram_slots, "circle+box hist slot count");
    bool all_finite = true;
    bool imag_zero = true;
    bool deterministic = (hist1.q.size() == hist2.q.size() && hist1.b.size() == hist2.b.size());
    float q_sum = 0.f;
    float b_sum = 0.f;
    for (std::size_t i = 0; i < hist1.q.size(); ++i) {
      if (!std::isfinite(hist1.q[i].re) || !std::isfinite(hist1.q[i].im)) all_finite = false;
      if (hist1.q[i].im != 0.f) imag_zero = false;
      if (hist1.q[i].re != hist2.q[i].re || hist1.q[i].im != hist2.q[i].im) deterministic = false;
      q_sum += std::fabs(hist1.q[i].re);
    }
    for (std::size_t i = 0; i < hist1.b.size(); ++i) {
      if (!std::isfinite(hist1.b[i].re) || !std::isfinite(hist1.b[i].im)) all_finite = false;
      if (hist1.b[i].im != 0.f) imag_zero = false;
      if (hist1.b[i].re != hist2.b[i].re || hist1.b[i].im != hist2.b[i].im) deterministic = false;
      b_sum += std::fabs(hist1.b[i].re);
    }
    expect(all_finite, "circle+box Pass A histogram finite");
    expect(imag_zero, "circle+box Pass A histogram imag == 0");
    expect(deterministic, "circle+box Pass A histogram deterministic");
    expect(q_sum > 0.f, "circle+box Pass A Q has non-zero entries");
    expect(b_sum > 0.f, "circle+box Pass A b has non-zero entries");

    // Pass B solve on week 3 circle+box scene (4x4, k=2, Helmholtz)
    const auto pass_b = hwods::solve_pass_b(hist1);
    expect(pass_b.ok, "circle+box Pass B solve succeeds");
    expect(pass_b.interface_values.size() == grid.histogram_slots,
           "circle+box Pass B output length matches slot count");
    expect(pass_b.relative_residual < 1e-5f, "circle+box Pass B residual < 1e-5");
    bool pb_finite = true;
    bool pb_imag_zero = true;
    for (const auto& u_s : pass_b.interface_values) {
      if (!std::isfinite(u_s.re) || !std::isfinite(u_s.im)) pb_finite = false;
      if (u_s.im != 0.f) pb_imag_zero = false;
    }
    expect(pb_finite, "circle+box Pass B interface values finite");
    expect(pb_imag_zero, "circle+box Pass B real Dirichlet keeps imag == 0");
  }
  {
    // Pass B complex linear solver: exact 3x3 complex (I - Q) u = b, singular guard, and bin unpack
    hwods::PassAHistogram hist;
    hist.slot_count = 3;
    hist.q = {
        {0.10f, 0.05f},  {0.25f, -0.10f}, {0.05f, 0.02f},
        {0.20f, 0.08f},  {0.05f, -0.04f}, {0.30f, 0.12f},
        {-0.05f, 0.06f}, {0.15f, -0.05f}, {0.10f, 0.03f},
    };
    const std::array<hwods::Complex32, 3> u_true{{
        {0.80f, -0.30f},
        {0.45f, 0.60f},
        {-0.20f, 0.25f},
    }};
    hist.b.assign(3, hwods::Complex32::zero());
    for (uint32_t s = 0; s < 3; ++s) {
      float re = u_true[s].re;
      float im = u_true[s].im;
      for (uint32_t t = 0; t < 3; ++t) {
        const auto q = hist.q_at(s, t);
        const auto u = u_true[t];
        re -= (q.re * u.re - q.im * u.im);
        im -= (q.re * u.im + q.im * u.re);
      }
      hist.b[s] = {re, im};
    }

    const auto res = hwods::solve_pass_b(hist);
    expect(res.ok, "Pass B exact 3x3 complex solve ok");
    expect(res.relative_residual < 1e-5f, "Pass B exact 3x3 residual < 1e-5");
    float max_err = 0.f;
    for (uint32_t s = 0; s < 3; ++s) {
      max_err = std::max(max_err, std::hypot(res.interface_values[s].re - u_true[s].re,
                                             res.interface_values[s].im - u_true[s].im));
    }
    expect(max_err < 1e-5f, "Pass B exact 3x3 complex solution matches u_true");

    // Singular system: Q = I => I - Q = 0
    hwods::PassAHistogram singular;
    singular.slot_count = 2;
    singular.q = {{1.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}, {1.f, 0.f}};
    singular.b = {{1.f, 0.f}, {1.f, 0.f}};
    const auto sing_res = hwods::solve_pass_b(singular);
    expect(!sing_res.ok, "Pass B rejects singular I - Q");

    // Fixed-point GPU bin unpack helper
    struct FakeBin {
      int32_t re;
      int32_t im;
    };
    const uint32_t walks = 10;
    const std::vector<FakeBin> raw{
        {2000000, 0}, {1000000, -500000}, {5000000, 0},
        {3000000, 500000}, {0, 0}, {4000000, 1000000},
    };
    const auto unpacked = hwods::unpack_pass_a_fixed_bins(raw, 2u, walks, 1e6f);
    expect(unpacked.slot_count == 2u, "unpack slot_count");
    expect(std::fabs(unpacked.q_at(0, 0).re - 0.2f) < 1e-6f, "unpack Q[0,0]");
    expect(std::fabs(unpacked.q_at(0, 1).im + 0.05f) < 1e-6f, "unpack Q[0,1].im");
    expect(std::fabs(unpacked.b[1].re - 0.4f) < 1e-6f &&
               std::fabs(unpacked.b[1].im - 0.1f) < 1e-6f,
           "unpack b[1]");
  }
  {
    // Pass B empty-tank unit test (plan-w3): k = 0, weight = 1, consistent with u = 1 - x
    // on co-edges and on a single interior sample.
    const auto scene = hwods::SceneSdf::empty_tank(1.f, 1.f);
    const auto grid =
        hwods::TileGrid::build({1.f, 1.f}, 2, 2, [](auto, auto) { return true; });
    expect(grid.histogram_slots == 4, "2x2 all-slotted grid has 4 interior co-edges");

    hwods::WalkConfig cfg;
    cfg.k = 0.f;
    cfg.helmholtz = false;
    cfg.eps = 1e-4f;
    cfg.max_steps = 256;
    cfg.radius_cap = 0.03f;

    // Build symmetric (two-sided) Laplace transition histogram across both adjacent tiles
    // of each interior co-edge so the harmonic mean-value identity holds on the interface.
    hwods::PassAHistogram hist;
    hist.slot_count = grid.histogram_slots;
    hist.q.assign(static_cast<std::size_t>(hist.slot_count) * hist.slot_count,
                  hwods::Complex32::zero());
    hist.b.assign(hist.slot_count, hwods::Complex32::zero());
    const uint32_t walks_per_side = 512;
    const float inv_total = 1.f / static_cast<float>(2u * walks_per_side);
    for (const auto& edge : grid.co_edges) {
      const uint32_t s = *edge.histogram_slot;
      const std::array<hwods::TileId, 2> sides{edge.left_or_bottom, edge.right_or_top};
      for (uint32_t side_idx = 0; side_idx < 2u; ++side_idx) {
        for (uint32_t w = 0; w < walks_per_side; ++w) {
          uint32_t seed =
              hwods::co_edge_walk_seed(19u + side_idx * 1000u, s, w);
          const auto res =
              hwods::walk_from_co_edge(scene, grid, edge, sides[side_idx], cfg, seed);
          if (res.exit == hwods::CoEdgeExitKind::CoEdge && res.dest_slot.has_value()) {
            hist.q_at(s, *res.dest_slot).re += res.total_weight * inv_total;
          } else if (res.exit == hwods::CoEdgeExitKind::Dirichlet) {
            const float u_b = hwods::dirichlet_on_boundary(
                res.endpoint[0], res.endpoint[1], scene.tank_size[0]);
            hist.b[s].re += res.total_weight * u_b * inv_total;
          }
        }
      }
    }

    const auto pb = hwods::solve_pass_b(hist);
    expect(pb.ok, "empty-tank 2x2 Pass B ok");
    expect(pb.relative_residual < 1e-5f, "empty-tank 2x2 Pass B residual < 1e-5");

    for (const auto& edge : grid.co_edges) {
      const uint32_t s = *edge.histogram_slot;
      const float x_mid = 0.5f * (edge.a[0] + edge.b[0]);
      const float expected = hwods::analytical_laplace_empty_tank(x_mid, 0.5f, 1.f);
      expect(std::fabs(pb.interface_values[s].re - expected) < 0.05f,
             "empty-tank Pass B co-edge matches 1 - x");
      expect(pb.interface_values[s].im == 0.f, "empty-tank Pass B imag == 0");
    }

    // Single interior sample p = (0.25, 0.25) inside tile (0, 0) = [0, 0.5] x [0, 0.5]:
    // short inside-tile Laplace walk exits on tank wall (u = 1 - x) or co-edge (Pass B u[slot]).
    const hwods::Tile& tile0 = grid.tiles[0];
    const uint32_t right_slot = *grid.co_edges[0].histogram_slot;  // vertical x=0.5, y in [0, 0.5]
    const uint32_t top_slot = *grid.co_edges[2].histogram_slot;    // horizontal y=0.5, x in [0, 0.5]
    uint32_t sample_seed = 777u;
    float sum = 0.f;
    uint32_t valid = 0;
    for (uint32_t w = 0; w < 512; ++w) {
      std::array<float, 2> p{0.25f, 0.25f};
      for (uint32_t step = 0; step < 256; ++step) {
        const float d_left = p[0] - tile0.min[0];
        const float d_right = tile0.max[0] - p[0];
        const float d_bottom = p[1] - tile0.min[1];
        const float d_top = tile0.max[1] - p[1];
        const float r = std::min(std::min(d_left, d_right), std::min(d_bottom, d_top));
        if (r <= cfg.eps) {
          if (d_left <= cfg.eps || d_bottom <= cfg.eps) {
            sum += hwods::dirichlet_on_boundary(std::clamp(p[0], 0.f, 1.f),
                                                std::clamp(p[1], 0.f, 1.f), 1.f);
          } else if (d_right <= cfg.eps) {
            sum += pb.interface_values[right_slot].re;
          } else {
            sum += pb.interface_values[top_slot].re;
          }
          ++valid;
          break;
        }
        const auto dir = hwods::sample_direction(sample_seed);
        p = {p[0] + dir[0] * r, p[1] + dir[1] * r};
      }
    }
    const float u_sample = valid > 0 ? sum / static_cast<float>(valid) : 0.f;
    const float u_exact = hwods::analytical_laplace_empty_tank(0.25f, 0.25f, 1.f);
    expect(valid == 512 && std::fabs(u_sample - u_exact) < 0.05f,
           "empty-tank Pass B single interior sample matches u = 1 - x");
  }
  {
    // CPU Pass C unit tests:
    // 1) Empty-tank Laplace (k = 0) with empty-tile fallback matches u = 1 - x.
    const auto empty_scene = hwods::SceneSdf::empty_tank(1.f, 1.f);
    const auto empty_grid =
        hwods::TileGrid::build({1.f, 1.f}, 4, 4, [](auto, auto) { return false; });
    hwods::WalkConfig lap_cfg;
    lap_cfg.k = 0.f;
    lap_cfg.helmholtz = false;
    lap_cfg.eps = 1e-4f;
    lap_cfg.max_steps = 64;
    lap_cfg.radius_cap = 0.5f;

    const auto empty_field =
        hwods::evaluate_pass_c_field(empty_scene, empty_grid, {}, 8, 8, lap_cfg, 256, 7u);
    expect(empty_field.empty_tile_pixels == 64 && empty_field.obstacle_tile_pixels == 0,
           "Pass C empty-tank labels all cells as empty-tile fallback");
    std::vector<float> approx_lap;
    std::vector<float> ref_lap;
    for (std::size_t j = 0; j < 8; ++j) {
      for (std::size_t i = 0; i < 8; ++i) {
        const float x = (static_cast<float>(i) + 0.5f) / 8.f;
        const float y = (static_cast<float>(j) + 0.5f) / 8.f;
        approx_lap.push_back(empty_field.values[empty_field.idx(i, j)].re);
        ref_lap.push_back(hwods::analytical_laplace_empty_tank(x, y, 1.f));
      }
    }
    expect(hwods::relative_rmse(approx_lap, ref_lap) < 0.05f,
           "Pass C empty-tile fallback matches u = 1 - x");

    // 2) All-slotted 2x2 empty tank with analytical u_interface matches u = 1 - x via co-edge hits.
    const auto slotted_grid =
        hwods::TileGrid::build({1.f, 1.f}, 2, 2, [](auto, auto) { return true; });
    std::vector<hwods::Complex32> u_exact_iface(slotted_grid.histogram_slots);
    for (const auto& edge : slotted_grid.co_edges) {
      const float x_mid = 0.5f * (edge.a[0] + edge.b[0]);
      u_exact_iface[*edge.histogram_slot] = {1.f - x_mid, 0.f};
    }
    const auto slotted_field = hwods::evaluate_pass_c_field(
        empty_scene, slotted_grid, u_exact_iface, 8, 8, lap_cfg, 256, 11u);
    expect(slotted_field.obstacle_tile_pixels == 64 && slotted_field.empty_tile_pixels == 0,
           "Pass C slotted grid uses obstacle-tile short walks");
    std::vector<float> approx_slotted;
    for (std::size_t j = 0; j < 8; ++j) {
      for (std::size_t i = 0; i < 8; ++i) {
        approx_slotted.push_back(slotted_field.values[slotted_field.idx(i, j)].re);
      }
    }
    expect(hwods::relative_rmse(approx_slotted, ref_lap) < 0.06f,
           "Pass C slotted tile short walks match u = 1 - x");

    // 3) Full CPU hybrid pipeline (Pass A -> Pass B -> Pass C) on circle_box_scene (4x4, k=2)
    const auto cb_scene = hwods::make_circle_box_scene(1.f, 1.f);
    const auto cb_grid = hwods::TileGrid::build(
        {1.f, 1.f}, 4, 4, [&cb_scene](std::array<float, 2> min, std::array<float, 2> max) {
          const std::array<std::array<float, 2>, 5> samples{{
              min,
              {max[0], min[1]},
              {min[0], max[1]},
              max,
              {0.5f * (min[0] + max[0]), 0.5f * (min[1] + max[1])},
          }};
          for (const auto& p : samples) {
            if (cb_scene.obstacle_distance(p) <= 0.f) return true;
          }
          return false;
        });
    hwods::WalkConfig h_cfg;
    h_cfg.k = 2.f;
    h_cfg.helmholtz = true;
    h_cfg.eps = 1e-4f;
    h_cfg.max_steps = 64;
    h_cfg.radius_cap = 0.15f;

    const auto h_hist = hwods::build_pass_a_histogram(cb_scene, cb_grid, h_cfg, 64, 1u);
    const auto h_pb = hwods::solve_pass_b(h_hist);
    expect(h_pb.ok, "circle+box Pass B ok before Pass C");
    const auto h_field = hwods::evaluate_pass_c_field(
        cb_scene, cb_grid, h_pb.interface_values, 16, 16, h_cfg, 32, 1u);
    expect(h_field.obstacle_tile_pixels > 0 && h_field.empty_tile_pixels > 0,
           "circle+box Pass C has both obstacle-tile and empty-fallback water cells");

    bool c_finite = true;
    bool c_solid_zero = true;
    for (std::size_t j = 0; j < 16; ++j) {
      const float y = (static_cast<float>(j) + 0.5f) / 16.f;
      for (std::size_t i = 0; i < 16; ++i) {
        const float x = (static_cast<float>(i) + 0.5f) / 16.f;
        const auto v = h_field.values[h_field.idx(i, j)];
        if (!std::isfinite(v.re) || !std::isfinite(v.im)) c_finite = false;
        if (cb_scene.obstacle_distance({x, y}) < h_cfg.eps && (v.re != 0.f || v.im != 0.f)) {
          c_solid_zero = false;
        }
      }
    }
    expect(c_finite, "circle+box Pass C field finite");
    expect(c_solid_zero, "circle+box Pass C inside obstacles is 0");
  }

  if (fails) {
    std::cerr << fails << " test(s) failed\n";
    return 1;
  }
  std::cout << "All algo tests passed\n";
  return 0;
}
