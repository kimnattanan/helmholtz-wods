#include "hwods/algo/pass_b.hpp"
#include "hwods/algo/pass_c.hpp"
#include "hwods/algo/sdf.hpp"
#include "hwods/algo/tiles.hpp"
#include "hwods/algo/walk_on_stars.hpp"
#include "hwods/eval/fdm.hpp"
#include "hwods/eval/rmse.hpp"
#include "hwods/gpu/vulkan_pass_a.hpp"
#include "hwods/gpu/vulkan_pass_c.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void print_usage(const char* prog) {
  std::cout << "Usage: " << prog << " [options]\n"
            << "  --scene <NAME>      circle-box (default) or example\n"
            << "  --walks <N>         Pass A walks per bucket (default: 64)\n"
            << "  --pass-c-walks <N>  Pass C walks per pixel (default: 64)\n"
            << "  --res <N>           Pass C / FDM grid size NxN (default: 32)\n"
            << "  --seed <S>          base uint32 seed (default: 1)\n"
            << "  --k <K>             wavenumber k (default: 2.0)\n"
            << "  --alpha <A>         Dirichlet scale alpha (default: 1.0)\n"
            << "  --cpu-only          skip GPU Vulkan Pass A and Pass C checks\n"
            << "  --help              show this help\n";
}

std::vector<hwods::Complex32> flatten_histogram(const hwods::PassAHistogram& hist) {
  const std::size_t S = hist.slot_count;
  std::vector<hwods::Complex32> out;
  out.reserve(S * (S + 1u));
  for (std::size_t s = 0; s < S; ++s) {
    for (std::size_t t = 0; t < S; ++t) {
      out.push_back(hist.q_at(static_cast<uint32_t>(s), static_cast<uint32_t>(t)));
    }
    out.push_back(hist.b[s]);
  }
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  std::string scene_name = "circle-box";
  uint32_t pass_a_walks = 64;
  uint32_t pass_c_walks = 64;
  uint32_t res = 32;
  uint32_t seed = 1;
  float k = 2.0f;
  float alpha = 1.0f;
  bool cpu_only = false;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto next_arg = [&](const char* name) -> const char* {
      if (i + 1 >= argc) {
        std::cerr << "Missing value for " << name << "\n";
        std::exit(1);
      }
      return argv[++i];
    };
    if (arg == "--scene") {
      scene_name = next_arg("--scene");
    } else if (arg == "--walks") {
      pass_a_walks = static_cast<uint32_t>(std::stoul(next_arg("--walks")));
    } else if (arg == "--pass-c-walks") {
      pass_c_walks = static_cast<uint32_t>(std::stoul(next_arg("--pass-c-walks")));
    } else if (arg == "--res") {
      res = static_cast<uint32_t>(std::stoul(next_arg("--res")));
    } else if (arg == "--seed") {
      seed = static_cast<uint32_t>(std::stoul(next_arg("--seed")));
    } else if (arg == "--k") {
      k = std::stof(next_arg("--k"));
    } else if (arg == "--alpha") {
      alpha = std::stof(next_arg("--alpha"));
    } else if (arg == "--cpu-only") {
      cpu_only = true;
    } else if (arg == "--help" || arg == "-h") {
      print_usage(argv[0]);
      return 0;
    } else {
      std::cerr << "Unknown option: " << arg << "\n";
      print_usage(argv[0]);
      return 1;
    }
  }

  const bool is_example = (scene_name == "example");
  if (!is_example && scene_name != "circle-box") {
    std::cerr << "Unknown scene: " << scene_name << " (expected circle-box or example)\n";
    return 1;
  }

  constexpr float kGateRmse = 1e-2f;
  constexpr uint32_t kTileNx = 4;
  constexpr uint32_t kTileNy = 4;
  const std::array<float, 2> tank{1.f, 1.f};

  hwods::WalkConfig cfg;
  cfg.k = k;
  cfg.helmholtz = (k != 0.f);
  cfg.eps = 1e-4f;
  cfg.max_steps = 64;
  cfg.radius_cap = 0.15f;
  cfg.alpha = alpha;

  const hwods::SceneSdf scene = is_example
                                    ? hwods::make_example_scene(tank[0], tank[1])
                                    : hwods::make_circle_box_scene(tank[0], tank[1]);

  // Match vulkan_pass_a.cpp / vulkan_fill.cpp 5-point tile obstacle test.
  const hwods::TileGrid grid = hwods::TileGrid::build(
      tank, kTileNx, kTileNy, [&scene](std::array<float, 2> min, std::array<float, 2> max) {
        const std::array<float, 2> c{0.5f * (min[0] + max[0]), 0.5f * (min[1] + max[1])};
        const float half_diag = 0.5f * std::hypot(max[0] - min[0], max[1] - min[1]);
        if (scene.obstacle_distance(c) <= half_diag) return true;
        const std::array<std::array<float, 2>, 5> samples{{
            min,
            {max[0], min[1]},
            {min[0], max[1]},
            max,
            {0.5f * (min[0] + max[0]), 0.5f * (min[1] + max[1])},
        }};
        for (const auto& p : samples) {
          if (scene.obstacle_distance(p) <= 0.f) return true;
        }
        return false;
      });

  std::cout << "=== Hybrid Agreement Check (" << scene_name << ") ===\n";
  std::cout << "Tank: " << tank[0] << "x" << tank[1]
            << " | tiles: " << kTileNx << "x" << kTileNy
            << " | interface_slots: " << grid.interface_slots
            << " | unique histogram_slots: " << grid.histogram_slots
            << " | field grid: " << res << "x" << res << "\n";
  std::cout << "Params: k=" << cfg.k << " alpha=" << cfg.alpha
            << " eps=" << cfg.eps << " max_steps=" << cfg.max_steps
            << " radius_cap=" << cfg.radius_cap
            << " passA_walks=" << pass_a_walks
            << " passC_walks=" << pass_c_walks
            << " seed=" << seed << "\n\n";

  // 1. GPU vs CPU unique Pass A. The shader writes N×(N+1) bins at interface_slot.
  //    Empty rows stay zero; Q_empty is stamped only by the CPU full solve below.
  bool gate_failed = false;
  float hist_rmse = -1.f;
  bool gpu_ran = false;

  if (!cpu_only) {
    try {
      const hwods::PassAHistogram cpu_unique =
          hwods::build_pass_a_unique_interface_histogram(scene, grid, cfg, pass_a_walks, seed);

      hwods::PassAParams a_params;
      a_params.tank_size = tank;
      a_params.k = cfg.k;
      a_params.eps = cfg.eps;
      a_params.max_steps = cfg.max_steps;
      a_params.walks_per_bucket = pass_a_walks;
      a_params.seed = seed;
      a_params.radius_cap = cfg.radius_cap;
      a_params.tile_nx = kTileNx;
      a_params.tile_ny = kTileNy;
      a_params.slot_count = grid.histogram_slots;
      a_params.interface_count = grid.interface_slots;
      a_params.alpha = cfg.alpha;

      const uint32_t bin_count =
          a_params.interface_count * (a_params.interface_count + 1u);
      hwods::VulkanPassA pass_a;
      const std::vector<hwods::PassABin> bins_raw =
          pass_a.dispatch(a_params, scene.obstacles, grid, bin_count);
      const hwods::PassAHistogram gpu_hist =
          hwods::unpack_pass_a_fixed_bins(bins_raw, a_params.interface_count, pass_a_walks);

      hist_rmse =
          hwods::relative_rmse_complex(flatten_histogram(gpu_hist), flatten_histogram(cpu_unique));
      gpu_ran = true;
      if (hist_rmse > kGateRmse) gate_failed = true;
    } catch (const std::exception& e) {
      std::cerr << "GPU Pass A error: " << e.what() << "\n";
      std::cerr << "Hint: set VK_ICD_FILENAMES=/opt/homebrew/etc/vulkan/icd.d/MoltenVK_icd.json "
                   "or re-run with --cpu-only.\n";
      return 1;
    }
  }

  // 2. Week 4 CPU Pass A (shared empty operator Q_empty + unique obstacle rows, full N x N)
  const auto cpu_a_t0 = std::chrono::steady_clock::now();
  float pass_a_mean_steps = 0.f;
  const hwods::PassAHistogram full_hist = hwods::build_pass_a_interface_histogram(
      scene, grid, cfg, pass_a_walks, seed, nullptr, &pass_a_mean_steps);
  const double cpu_a_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - cpu_a_t0)
          .count();

  // 3. CPU Pass B: solve (I - Q) u = b over all N interface_slots
  const auto pass_b_t0 = std::chrono::steady_clock::now();
  const hwods::PassBResult pass_b = hwods::solve_pass_b(full_hist);
  const double pass_b_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - pass_b_t0)
          .count();
  if (!pass_b.ok) {
    std::cerr << "FAIL: Pass B linear system (I - Q) u = b was singular or non-finite.\n";
    return 1;
  }

  // 4. GPU Pass C field from the same interface values, walks, and seed as the CPU field.
  std::vector<hwods::Complex32> gpu_field;
  bool gpu_c_ran = false;
  float field_rmse = -1.f;
  if (!cpu_only) {
    try {
      hwods::PassCParams c_params;
      c_params.tank_size = tank;
      c_params.width = res;
      c_params.height = res;
      c_params.k = cfg.k;
      c_params.eps = cfg.eps;
      c_params.max_steps = cfg.max_steps;
      c_params.walks_per_pixel = pass_c_walks;
      c_params.seed = seed;
      c_params.radius_cap = cfg.radius_cap;
      c_params.tile_nx = kTileNx;
      c_params.tile_ny = kTileNy;
      c_params.slot_count = grid.histogram_slots;
      c_params.interface_count = grid.interface_slots;
      c_params.alpha = cfg.alpha;
      c_params.skip_tiles = 0;

      hwods::VulkanPassC pass_c;
      gpu_field = pass_c.dispatch(c_params, scene.obstacles, grid, pass_b.interface_values);
      gpu_c_ran = true;
    } catch (const std::exception& e) {
      std::cerr << "GPU Pass C error: " << e.what() << "\n";
      std::cerr << "Hint: set VK_ICD_FILENAMES=/opt/homebrew/etc/vulkan/icd.d/MoltenVK_icd.json "
                   "or re-run with --cpu-only.\n";
      return 1;
    }
  }

  // 5. CPU Pass C (all water pixels tile-capped using shared empty operator — no fallback)
  const auto cpu_c_t0 = std::chrono::steady_clock::now();
  const hwods::PassCField cpu_field = hwods::evaluate_pass_c_field(
      scene, grid, pass_b.interface_values, res, res, cfg, pass_c_walks, seed);
  const double cpu_c_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - cpu_c_t0)
          .count();

  // 6. FDM reference
  auto fdm_grid = hwods::FdmGrid::zeros(res, res, tank, cfg.k, cfg.alpha);
  hwods::solve_helmholtz_fdm(fdm_grid, &scene);

  std::vector<hwods::Complex32> fdm_water;
  std::vector<hwods::Complex32> hybrid_water;
  float field_min = 1e9f;
  float field_max = -1e9f;
  const float hx = tank[0] / static_cast<float>(res);
  const float hy = tank[1] / static_cast<float>(res);

  for (uint32_t j = 0; j < res; ++j) {
    const float y = (static_cast<float>(j) + 0.5f) * hy;
    for (uint32_t i = 0; i < res; ++i) {
      const float x = (static_cast<float>(i) + 0.5f) * hx;
      if (scene.obstacle_distance({x, y}) > 0.01f) {
        const auto fdm_val = fdm_grid.values[fdm_grid.idx(i, j)];
        const auto hyb_val = cpu_field.values[cpu_field.idx(i, j)];
        fdm_water.push_back(fdm_val);
        hybrid_water.push_back(hyb_val);
        field_min = std::min(field_min, fdm_val.re);
        field_max = std::max(field_max, fdm_val.re);
      }
    }
  }
  const float hybrid_vs_fdm_rmse = hwods::relative_rmse_complex(hybrid_water, fdm_water);

  if (gpu_c_ran) {
    if (gpu_field.size() != cpu_field.values.size()) {
      std::cerr << "FAIL: GPU Pass C field size does not match the CPU field.\n";
      return 1;
    }
    std::vector<hwods::Complex32> gpu_water;
    std::vector<hwods::Complex32> cpu_water;
    const float hx_c = tank[0] / static_cast<float>(res);
    const float hy_c = tank[1] / static_cast<float>(res);
    for (uint32_t j = 0; j < res; ++j) {
      const float y = (static_cast<float>(j) + 0.5f) * hy_c;
      for (uint32_t i = 0; i < res; ++i) {
        const float x = (static_cast<float>(i) + 0.5f) * hx_c;
        if (!scene.obstacles.empty() && scene.obstacle_distance({x, y}) < cfg.eps) continue;
        gpu_water.push_back(gpu_field[cpu_field.idx(i, j)]);
        cpu_water.push_back(cpu_field.values[cpu_field.idx(i, j)]);
      }
    }
    if (cpu_water.empty()) {
      std::cerr << "FAIL: GPU vs CPU Pass C has no water cells.\n";
      return 1;
    }
    field_rmse = hwods::relative_rmse_complex(gpu_water, cpu_water);
    if (field_rmse > kGateRmse) gate_failed = true;
  }

  // 7. Zero-Neumann normal derivative |dn u| / range(u)
  constexpr float delta = 0.015f;
  constexpr uint32_t dn_walks = 256;
  std::vector<float> all_dns;
  auto sample_dn = [&](std::array<float, 2> bp, uint32_t sample_id) {
    const auto q = scene.query(bp, cfg.eps);
    const auto n = q.gradient;
    const std::array<float, 2> p_near{bp[0] + n[0] * 1e-3f, bp[1] + n[1] * 1e-3f};
    const std::array<float, 2> p_far{bp[0] + n[0] * delta, bp[1] + n[1] * delta};
    const auto u0 = hwods::estimate_pass_c_at_point(
        scene, grid, pass_b.interface_values, p_near, cfg, dn_walks, seed + 10000u + sample_id);
    const auto u1 = hwods::estimate_pass_c_at_point(
        scene, grid, pass_b.interface_values, p_far, cfg, dn_walks, seed + 10000u + sample_id);
    all_dns.push_back(std::fabs(u1.re - u0.re) / delta);
  };

  uint32_t sid = 0;
  const std::array<float, 2> box_c{0.8f, 0.72f};
  const std::array<float, 2> box_he{0.1f, 0.07f};
  for (int s = 0; s < 8; ++s) {
    const float t = (static_cast<float>(s) + 0.5f) / 8.f;
    const float x = box_c[0] - box_he[0] + 2.f * box_he[0] * t;
    const float y = box_c[1] - box_he[1] + 2.f * box_he[1] * t;
    sample_dn({x, box_c[1] - box_he[1]}, sid++);
    sample_dn({x, box_c[1] + box_he[1]}, sid++);
    sample_dn({box_c[0] - box_he[0], y}, sid++);
    sample_dn({box_c[0] + box_he[0], y}, sid++);
  }
  const std::array<float, 2> circle_c{0.3f, 0.5f};
  constexpr float circle_r = 0.12f;
  for (int s = 0; s < 16; ++s) {
    const float theta = 2.f * std::numbers::pi_v<float> * (static_cast<float>(s) + 0.5f) / 16.f;
    const std::array<float, 2> bp{circle_c[0] + circle_r * std::cos(theta),
                                  circle_c[1] + circle_r * std::sin(theta)};
    if (std::fabs(scene.obstacle_distance(bp)) < 0.01f) {
      sample_dn(bp, sid++);
    }
  }
  const float mean_dn = hwods::mean_normal_derivative_over_range(all_dns, field_min, field_max);

  std::cout << std::fixed << std::setprecision(5);
  std::cout << "\n--- Agreement Results ---\n";
  if (gpu_ran) {
    std::cout << "  GPU vs CPU Pass A histogram rel. RMSE = " << hist_rmse
              << (hist_rmse <= kGateRmse ? "  [PASS <= 1e-2]\n" : "  [FAIL > 1e-2]\n");
  } else {
    std::cout << "  GPU Pass A check                      = skipped (--cpu-only)\n";
  }
  if (gpu_c_ran) {
    std::cout << "  GPU vs CPU Pass C field rel. RMSE     = " << field_rmse
              << (field_rmse <= kGateRmse ? "  [PASS <= 1e-2]\n" : "  [FAIL > 1e-2]\n");
  } else {
    std::cout << "  GPU Pass C check                      = skipped (--cpu-only)\n";
  }
  std::cout << "  CPU Hybrid vs FDM rel. RMSE           = " << hybrid_vs_fdm_rmse
            << " (" << hybrid_water.size() << " water cells)\n";
  std::cout << "  Pass C water pixels (tile-capped)     = " << cpu_field.tile_capped_pixels
            << " / " << cpu_field.water_pixels << "\n";
  std::cout << "  Mean |dn u| / range(u)                = " << mean_dn
            << " (" << all_dns.size() << " pts, FDM range [" << field_min << ", " << field_max
            << "])\n";

  std::cout << "\n--- Solve & Timings ---\n";
  std::cout << "  Pass B solve: ok=true"
            << " | N=" << full_hist.slot_count
            << " | min_pivot=" << std::scientific << std::setprecision(3) << pass_b.min_pivot
            << " | rel_residual=" << pass_b.relative_residual << "\n";
  std::cout << std::fixed << std::setprecision(4);
  std::cout << "  pass-a-cpu = " << cpu_a_ms << " ms  (mean steps=" << std::setprecision(2)
            << pass_a_mean_steps << ")\n";
  std::cout << std::setprecision(4);
  std::cout << "  pass-b     = " << pass_b_ms << " ms  (CPU fence)\n";
  std::cout << "  pass-c-cpu = " << cpu_c_ms << " ms  (mean steps=" << std::setprecision(2)
            << cpu_field.mean_steps << ")\n";

  if (gate_failed) {
    std::cerr << "\nFAIL: GPU vs CPU relative RMSE exceeded gate (1e-2).\n";
    return 1;
  }

  std::cout << "\nOK: hybrid-check complete.\n";
  return 0;
}
