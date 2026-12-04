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
  }

  if (fails) {
    std::cerr << fails << " test(s) failed\n";
    return 1;
  }
  std::cout << "All algo tests passed\n";
  return 0;
}
