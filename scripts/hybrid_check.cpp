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
            << "  --walks <N>         Pass A walks per bucket (default: 64)\n"
            << "  --pass-c-walks <N>  Pass C walks per pixel (default: 64)\n"
            << "  --res <N>           Pass C / FDM grid size NxN (default: 32)\n"
            << "  --seed <S>          base uint32 seed (default: 1)\n"
            << "  --k <K>             wavenumber k (default: 2.0)\n"
            << "  --cpu-only          skip GPU Vulkan Pass A / Pass C checks\n"
            << "  --help              show this help\n";
}

/// Flatten PassAHistogram into S * (S + 1) Complex32 entries (row s: Q[s, 0..S-1], b[s]).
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
  uint32_t pass_a_walks = 64;
  uint32_t pass_c_walks = 64;
  uint32_t res = 32;
  uint32_t seed = 1;
  float k = 2.0f;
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
    if (arg == "--walks") {
      pass_a_walks = static_cast<uint32_t>(std::stoul(next_arg("--walks")));
    } else if (arg == "--pass-c-walks") {
      pass_c_walks = static_cast<uint32_t>(std::stoul(next_arg("--pass-c-walks")));
    } else if (arg == "--res") {
      res = static_cast<uint32_t>(std::stoul(next_arg("--res")));
    } else if (arg == "--seed") {
      seed = static_cast<uint32_t>(std::stoul(next_arg("--seed")));
    } else if (arg == "--k") {
      k = std::stof(next_arg("--k"));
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

  const hwods::SceneSdf scene = hwods::make_circle_box_scene(tank[0], tank[1]);

  // Match vulkan_pass_a.cpp / vulkan_fill.cpp 5-point tile obstacle test exactly.
  const hwods::TileGrid grid = hwods::TileGrid::build(
      tank, kTileNx, kTileNy, [&scene](std::array<float, 2> min, std::array<float, 2> max) {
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

  std::cout << "=== Week 3 Hybrid Agreement Check (circle_box_scene) ===\n";
  std::cout << "Tank: " << tank[0] << "x" << tank[1]
            << " | tiles: " << kTileNx << "x" << kTileNy
            << " | slotted co-edges: " << grid.histogram_slots
            << " | field grid: " << res << "x" << res << "\n";
  std::cout << "Params: k=" << cfg.k
            << " eps=" << cfg.eps
            << " max_steps=" << cfg.max_steps
            << " radius_cap=" << cfg.radius_cap
            << " passA_walks=" << pass_a_walks
            << " passC_walks=" << pass_c_walks
            << " seed=" << seed << "\n";
  std::cout << "Empty tiles (Week 3 fallback): walks straight to tank Dirichlet wall.\n\n";

  // 1. CPU Pass A histogram
  const auto cpu_a_t0 = std::chrono::steady_clock::now();
  const hwods::PassAHistogram cpu_hist =
      hwods::build_pass_a_histogram(scene, grid, cfg, pass_a_walks, seed);
  const double cpu_a_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - cpu_a_t0)
          .count();

  // 2. GPU Pass A readback & comparison
  bool gate_failed = false;
  float hist_rmse = -1.f;
  hwods::PassAHistogram gpu_hist;
  bool gpu_ran = false;

  if (!cpu_only) {
    try {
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
      a_params.alpha = 1.f;

      const uint32_t bin_count = a_params.slot_count * (a_params.slot_count + 1u);
      hwods::VulkanPassA pass_a;
      const std::vector<hwods::PassABin> bins_raw =
          pass_a.dispatch(a_params, scene.obstacles, grid, bin_count);
      gpu_hist = hwods::unpack_pass_a_fixed_bins(bins_raw, a_params.slot_count, pass_a_walks);

      const auto gpu_flat = flatten_histogram(gpu_hist);
      const auto cpu_flat = flatten_histogram(cpu_hist);
      hist_rmse = hwods::relative_rmse_complex(gpu_flat, cpu_flat);
      gpu_ran = true;
      if (hist_rmse > kGateRmse) {
        gate_failed = true;
      }
    } catch (const std::exception& e) {
      std::cerr << "GPU Pass A error: " << e.what() << "\n";
      std::cerr << "Hint: set VK_ICD_FILENAMES=/opt/homebrew/etc/vulkan/icd.d/MoltenVK_icd.json "
                   "or re-run with --cpu-only.\n";
      return 1;
    }
  }

  // 3. CPU Pass B: solve (I - Q) u = b
  const auto pass_b_t0 = std::chrono::steady_clock::now();
  const hwods::PassBResult pass_b = hwods::solve_pass_b(cpu_hist);
  const double pass_b_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - pass_b_t0)
          .count();
  if (!pass_b.ok) {
    std::cerr << "FAIL: Pass B linear system (I - Q) u = b was singular or non-finite.\n";
    return 1;
  }

  // 4. CPU Pass C coarse field
  const auto cpu_c_t0 = std::chrono::steady_clock::now();
  const hwods::PassCField cpu_field = hwods::evaluate_pass_c_field(
      scene, grid, pass_b.interface_values, res, res, cfg, pass_c_walks, seed);
  const double cpu_c_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - cpu_c_t0)
          .count();

  // 5. GPU Pass C readback & comparison on water cells
  float pass_c_rmse = -1.f;
  std::size_t water_cells_gpu = 0;

  if (!cpu_only) {
    try {
      hwods::PassCParams c_params;
      c_params.tank_size = tank;
      c_params.width = res;
      c_params.height = res;
      c_params.k = cfg.k;
      c_params.eps = cfg.eps;
      c_params.max_steps = cfg.max_steps;
      c_params.phase = 0.f;
      c_params.walks_per_pixel = pass_c_walks;
      c_params.seed = seed;
      c_params.radius_cap = cfg.radius_cap;
      c_params.tile_nx = kTileNx;
      c_params.tile_ny = kTileNy;
      c_params.slot_count = grid.histogram_slots;
      c_params.interface_count = grid.interface_slots;
      c_params.alpha = 1.f;

      hwods::VulkanPassC pass_c;
      const std::vector<hwods::Complex32> gpu_field =
          pass_c.dispatch(c_params, scene.obstacles, grid, pass_b.interface_values);

      std::vector<hwods::Complex32> gpu_water;
      std::vector<hwods::Complex32> cpu_water;
      const float hx = tank[0] / static_cast<float>(res);
      const float hy = tank[1] / static_cast<float>(res);
      for (uint32_t j = 0; j < res; ++j) {
        const float y = (static_cast<float>(j) + 0.5f) * hy;
        for (uint32_t i = 0; i < res; ++i) {
          const float x = (static_cast<float>(i) + 0.5f) * hx;
          if (scene.obstacle_distance({x, y}) > cfg.eps) {
            const std::size_t idx = static_cast<std::size_t>(j) * res + i;
            gpu_water.push_back(gpu_field[idx]);
            cpu_water.push_back(cpu_field.values[idx]);
          }
        }
      }
      water_cells_gpu = gpu_water.size();
      pass_c_rmse = hwods::relative_rmse_complex(gpu_water, cpu_water);
      if (pass_c_rmse > kGateRmse) {
        gate_failed = true;
      }
    } catch (const std::exception& e) {
      std::cerr << "GPU Pass C error: " << e.what() << "\n";
      return 1;
    }
  }

  // 6. FDM reference on circle_box_scene (record only in Week 3)
  auto fdm_grid = hwods::FdmGrid::zeros(res, res, tank, cfg.k);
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

  // 7. Zero-Neumann normal derivative |dn u| / range(u) on circle and box
  //    circle_box_scene: circle center=(0.3, 0.5) r=0.12; box center=(0.8, 0.72) he=(0.1, 0.07)
  constexpr float delta = 0.015f;
  constexpr uint32_t dn_walks = 256;
  std::vector<float> circle_dns;
  std::vector<float> box_dns;
  std::vector<float> all_dns;

  auto sample_dn = [&](std::array<float, 2> bp, uint32_t sample_id, std::vector<float>& dst) {
    const auto q = scene.query(bp, cfg.eps);
    const auto n = q.gradient;
    const std::array<float, 2> p_near{bp[0] + n[0] * 1e-3f, bp[1] + n[1] * 1e-3f};
    const std::array<float, 2> p_far{bp[0] + n[0] * delta, bp[1] + n[1] * delta};
    // Coupled seeds to reduce Monte Carlo finite-difference noise.
    const auto u0 = hwods::estimate_pass_c_at_point(
        scene, grid, pass_b.interface_values, p_near, cfg, dn_walks, seed + 10000u + sample_id);
    const auto u1 = hwods::estimate_pass_c_at_point(
        scene, grid, pass_b.interface_values, p_far, cfg, dn_walks, seed + 10000u + sample_id);
    const float dn = std::fabs(u1.re - u0.re) / delta;
    dst.push_back(dn);
    all_dns.push_back(dn);
  };

  uint32_t sid = 0;
  const std::array<float, 2> circle_c{0.3f, 0.5f};
  constexpr float circle_r = 0.12f;
  for (int s = 0; s < 16; ++s) {
    const float theta = 2.f * std::numbers::pi_v<float> * (static_cast<float>(s) + 0.5f) / 16.f;
    sample_dn({circle_c[0] + circle_r * std::cos(theta),
               circle_c[1] + circle_r * std::sin(theta)},
              sid++, circle_dns);
  }

  const std::array<float, 2> box_c{0.8f, 0.72f};
  const std::array<float, 2> box_he{0.1f, 0.07f};
  for (int s = 0; s < 8; ++s) {
    const float t = (static_cast<float>(s) + 0.5f) / 8.f;
    const float x = box_c[0] - box_he[0] + 2.f * box_he[0] * t;
    const float y = box_c[1] - box_he[1] + 2.f * box_he[1] * t;
    sample_dn({x, box_c[1] - box_he[1]}, sid++, box_dns);
    sample_dn({x, box_c[1] + box_he[1]}, sid++, box_dns);
    sample_dn({box_c[0] - box_he[0], y}, sid++, box_dns);
    sample_dn({box_c[0] + box_he[0], y}, sid++, box_dns);
  }

  const float mean_dn_circle =
      hwods::mean_normal_derivative_over_range(circle_dns, field_min, field_max);
  const float mean_dn_box =
      hwods::mean_normal_derivative_over_range(box_dns, field_min, field_max);
  const float mean_dn_all =
      hwods::mean_normal_derivative_over_range(all_dns, field_min, field_max);

  // 8. Print structured report
  std::cout << std::fixed << std::setprecision(5);
  std::cout << "\n--- Agreement Results ---\n";
  if (gpu_ran) {
    std::cout << "  GPU vs CPU Pass A histogram rel. RMSE = " << hist_rmse
              << (hist_rmse <= kGateRmse ? "  [PASS <= 1e-2]\n" : "  [FAIL > 1e-2]\n");
    std::cout << "  GPU vs CPU Pass C field rel. RMSE     = " << pass_c_rmse
              << " (" << water_cells_gpu << " water cells)"
              << (pass_c_rmse <= kGateRmse ? "  [PASS <= 1e-2]\n" : "  [FAIL > 1e-2]\n");
  } else {
    std::cout << "  GPU vs CPU checks                     = skipped (--cpu-only)\n";
  }
  std::cout << "  CPU Hybrid vs FDM rel. RMSE (record)  = " << hybrid_vs_fdm_rmse
            << " (" << hybrid_water.size() << " water cells)\n";
  std::cout << "  Pass C water pixels (obstacle tiles)  = " << cpu_field.obstacle_tile_pixels
            << "\n";
  std::cout << "  Pass C water pixels (empty fallback)  = " << cpu_field.empty_tile_pixels
            << "  [Week 3 empty-tile fallback]\n";
  std::cout << "  Mean |dn u| / range(u) [circle]       = " << mean_dn_circle
            << " (" << circle_dns.size() << " pts)\n";
  std::cout << "  Mean |dn u| / range(u) [box]          = " << mean_dn_box
            << " (" << box_dns.size() << " pts)\n";
  std::cout << "  Mean |dn u| / range(u) [combined]     = " << mean_dn_all
            << " (FDM range [" << field_min << ", " << field_max << "])\n";

  std::cout << "\n--- Solve & Timings ---\n";
  std::cout << "  Pass B solve: ok=true"
            << " | min_pivot=" << std::scientific << std::setprecision(3) << pass_b.min_pivot
            << " | rel_residual=" << pass_b.relative_residual << "\n";
  std::cout << std::fixed << std::setprecision(4);
  std::cout << "  pass-a-cpu = " << cpu_a_ms << " ms\n";
  std::cout << "  pass-b     = " << pass_b_ms << " ms  (CPU fence)\n";
  std::cout << "  pass-c-cpu = " << cpu_c_ms << " ms\n";
  if (!gpu_ran) {
    std::cout << "  (GPU pass-a / pass-c printed via GpuSubmitTimer when run without --cpu-only; "
                 "pass-d printed by ./build/helmholtz-wods)\n";
  }

  if (gate_failed) {
    std::cerr << "\nFAIL: GPU vs CPU relative RMSE exceeded gate (1e-2).\n";
    return 1;
  }

  std::cout << "\nOK: hybrid-check complete.\n";
  return 0;
}
