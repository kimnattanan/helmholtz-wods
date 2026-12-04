#include "hwods/algo/pass_b.hpp"
#include "hwods/algo/sdf.hpp"
#include "hwods/algo/tiles.hpp"
#include "hwods/algo/walk_on_stars.hpp"
#include "hwods/eval/laplace.hpp"

#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {

void print_usage(const char* prog) {
  std::cout << "Usage: " << prog << " [options]\n"
            << "  --walks <N>      walks per bucket (default: 64, or 512 with --empty-tank)\n"
            << "  --seed <S>       base uint32 seed0 (default: 42)\n"
            << "  --k <K>          wavenumber k (default: 2.0)\n"
            << "  --radius-cap <R> max star radius (default: 0.15, or 0.03 with --empty-tank)\n"
            << "  --max-steps <M>  max steps per walk (default: 64, or 256 with --empty-tank)\n"
            << "  --nx <N>         tile grid nx (default: 4, or 2 with --empty-tank)\n"
            << "  --ny <N>         tile grid ny (default: 4, or 2 with --empty-tank)\n"
            << "  --laplace        disable Helmholtz 1/J0 weights (k = 0)\n"
            << "  --empty-tank     empty-tank k=0 two-sided sanity check vs u = 1 - x\n"
            << "  --help           show this help\n";
}

hwods::PassAHistogram build_symmetric_empty_tank_histogram(
    const hwods::SceneSdf& scene, const hwods::TileGrid& grid,
    const hwods::WalkConfig& cfg, uint32_t walks_per_bucket, uint32_t seed0) {
  hwods::PassAHistogram hist;
  hist.slot_count = grid.histogram_slots;
  const std::size_t S = static_cast<std::size_t>(hist.slot_count);
  hist.q.assign(S * S, hwods::Complex32::zero());
  hist.b.assign(S, hwods::Complex32::zero());
  if (hist.slot_count == 0u || walks_per_bucket == 0u) return hist;

  const uint32_t walks_per_side = std::max(1u, walks_per_bucket / 2u);
  const float inv_total = 1.f / static_cast<float>(2u * walks_per_side);

  for (const auto& edge : grid.co_edges) {
    if (!edge.histogram_slot.has_value()) continue;
    const uint32_t s = *edge.histogram_slot;
    const std::array<hwods::TileId, 2> sides{edge.left_or_bottom, edge.right_or_top};
    for (uint32_t side_idx = 0; side_idx < 2u; ++side_idx) {
      for (uint32_t w = 0; w < walks_per_side; ++w) {
        uint32_t seed = hwods::co_edge_walk_seed(seed0 + side_idx * 1000u, s, w);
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
  return hist;
}

}  // namespace

int main(int argc, char** argv) {
  bool empty_tank = false;
  bool set_walks = false;
  bool set_radius_cap = false;
  bool set_max_steps = false;
  bool set_nx = false;
  bool set_ny = false;

  uint32_t walks_per_bucket = 64;
  uint32_t seed0 = 42;
  uint32_t nx = 4;
  uint32_t ny = 4;

  hwods::WalkConfig cfg;
  cfg.k = 2.0f;
  cfg.helmholtz = true;
  cfg.radius_cap = 0.15f;
  cfg.eps = 1e-4f;
  cfg.max_steps = 64;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto next_arg = [&](const char* name) -> const char* {
      if (i + 1 >= argc) {
        std::cerr << "Missing value for " << name << "\n";
        std::exit(1);
      }
      return argv[++i];
    };
    if (arg == "--walks") {
      walks_per_bucket = static_cast<uint32_t>(std::stoul(next_arg("--walks")));
      set_walks = true;
    } else if (arg == "--seed") {
      seed0 = static_cast<uint32_t>(std::stoul(next_arg("--seed")));
    } else if (arg == "--k") {
      cfg.k = std::stof(next_arg("--k"));
    } else if (arg == "--radius-cap") {
      cfg.radius_cap = std::stof(next_arg("--radius-cap"));
      set_radius_cap = true;
    } else if (arg == "--max-steps") {
      cfg.max_steps = static_cast<uint32_t>(std::stoul(next_arg("--max-steps")));
      set_max_steps = true;
    } else if (arg == "--nx") {
      nx = static_cast<uint32_t>(std::stoul(next_arg("--nx")));
      set_nx = true;
    } else if (arg == "--ny") {
      ny = static_cast<uint32_t>(std::stoul(next_arg("--ny")));
      set_ny = true;
    } else if (arg == "--laplace") {
      cfg.helmholtz = false;
      cfg.k = 0.0f;
    } else if (arg == "--empty-tank") {
      empty_tank = true;
      cfg.helmholtz = false;
      cfg.k = 0.0f;
    } else if (arg == "--help" || arg == "-h") {
      print_usage(argv[0]);
      return 0;
    } else {
      std::cerr << "Unknown option: " << arg << "\n";
      print_usage(argv[0]);
      return 1;
    }
  }

  if (empty_tank) {
    if (!set_walks) walks_per_bucket = 1024;
    if (!set_radius_cap) cfg.radius_cap = 0.03f;
    if (!set_max_steps) cfg.max_steps = 256;
    if (!set_nx) nx = 2;
    if (!set_ny) ny = 2;
  }

  const std::array<float, 2> tank{1.f, 1.f};
  const hwods::SceneSdf scene = empty_tank
                                    ? hwods::SceneSdf::empty_tank(tank[0], tank[1])
                                    : hwods::make_circle_box_scene(tank[0], tank[1]);

  const hwods::TileGrid grid =
      empty_tank
          ? hwods::TileGrid::build(tank, nx, ny, [](auto, auto) { return true; })
          : hwods::TileGrid::build(tank, nx, ny, [&](auto min, auto max) {
              const std::array<float, 2> c{0.5f * (min[0] + max[0]),
                                           0.5f * (min[1] + max[1])};
              const float half_diag =
                  0.5f * std::hypot(max[0] - min[0], max[1] - min[1]);
              return scene.obstacle_distance(c) <= half_diag;
            });

  const auto pass_a_t0 = std::chrono::steady_clock::now();
  const hwods::PassAHistogram hist =
      empty_tank
          ? build_symmetric_empty_tank_histogram(scene, grid, cfg, walks_per_bucket,
                                                 seed0)
          : hwods::build_pass_a_histogram(scene, grid, cfg, walks_per_bucket, seed0);
  const auto pass_a_t1 = std::chrono::steady_clock::now();
  const double pass_a_ms =
      std::chrono::duration<double, std::milli>(pass_a_t1 - pass_a_t0).count();

  const auto pass_b_t0 = std::chrono::steady_clock::now();
  const hwods::PassBResult res = hwods::solve_pass_b(hist);
  const auto pass_b_t1 = std::chrono::steady_clock::now();
  const double pass_b_ms =
      std::chrono::duration<double, std::milli>(pass_b_t1 - pass_b_t0).count();

  std::cout << "=== CPU Pass B: Solve (I - Q) u = b ===\n";
  std::cout << "Scene: " << (empty_tank ? "empty_tank (two-sided)" : "circle_box_scene")
            << " (" << tank[0] << "x" << tank[1]
            << ", obstacles=" << scene.obstacles.size() << ")\n";
  std::cout << "Grid: " << nx << "x" << ny
            << " | slotted co-edges=" << hist.slot_count << "\n";
  std::cout << "Walk: " << (cfg.helmholtz ? "Helmholtz" : "Laplace")
            << " k=" << cfg.k
            << " radius_cap=" << cfg.radius_cap
            << " eps=" << cfg.eps
            << " max_steps=" << cfg.max_steps
            << " walks/bucket=" << walks_per_bucket
            << " seed0=" << seed0 << "\n";
  std::cout << std::fixed << std::setprecision(4)
            << "Timing: pass-a-cpu=" << pass_a_ms << " ms"
            << " | pass-b=" << pass_b_ms << " ms\n";
  std::cout << "Solve: ok=" << (res.ok ? "true" : "false")
            << " | min_pivot=" << std::scientific << std::setprecision(3) << res.min_pivot
            << " | rel_residual=" << res.relative_residual << "\n\n";

  if (!res.ok) {
    std::cerr << "FAIL: Pass B linear system (I - Q) u = b was singular or non-finite.\n";
    return 1;
  }

  std::cout << std::fixed;
  if (empty_tank) {
    std::cout << "slot  kind  segment                 u_re      u_im      exact(1-x)  abs_err\n";
  } else {
    std::cout << "slot  kind  segment                 u_re      u_im\n";
  }

  float max_err = 0.f;
  for (const auto& edge : grid.co_edges) {
    if (!edge.histogram_slot.has_value()) continue;
    const uint32_t s = *edge.histogram_slot;
    const char kind = (edge.kind == hwods::CoEdgeKind::InteriorHorizontal) ? 'H' : 'V';
    const hwods::Complex32 u = res.interface_values[s];

    std::cout << std::setw(4) << s << "  "
              << std::setw(4) << kind << "  "
              << "(" << std::setprecision(2) << edge.a[0] << "," << edge.a[1] << ")->("
              << edge.b[0] << "," << edge.b[1] << ")  "
              << std::setprecision(5)
              << std::setw(8) << u.re << "  "
              << std::setw(8) << u.im;
    if (empty_tank) {
      const float x_mid = 0.5f * (edge.a[0] + edge.b[0]);
      const float exact = hwods::analytical_laplace_empty_tank(x_mid, 0.5f, tank[0]);
      const float err = std::fabs(u.re - exact);
      max_err = std::max(max_err, err);
      std::cout << "  " << std::setw(10) << exact << "  " << std::setw(8) << err;
    }
    std::cout << "\n";
  }

  if (empty_tank) {
    std::cout << "\nMax |u_re - (1 - x)| = " << std::setprecision(5) << max_err << "\n";
  }

  return 0;
}
