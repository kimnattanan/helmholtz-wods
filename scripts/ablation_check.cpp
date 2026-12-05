#include "hwods/algo/pass_b.hpp"
#include "hwods/algo/pass_c.hpp"
#include "hwods/algo/sdf.hpp"
#include "hwods/algo/tiles.hpp"
#include "hwods/algo/walk_on_stars.hpp"
#include "hwods/eval/fdm.hpp"
#include "hwods/eval/laplace.hpp"
#include "hwods/eval/rmse.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numbers>
#include <string>
#include <vector>

namespace {

void print_usage(const char* prog) {
  std::cout << "Usage: " << prog << " [options]\n"
            << "  --pass-c-walks <N>  equal walks/pixel for Pass C & pure WoS (default: 32)\n"
            << "  --res <N>           evaluation grid NxN (default: 32)\n"
            << "  --k <K>             wavenumber k (default: 2.0)\n"
            << "  --seed <S>          base seed (default: 1)\n"
            << "  --csv <PATH>        CSV output path (default: build/ablation.csv)\n"
            << "  --help              show this help\n";
}

hwods::TileGrid build_scene_grid(const hwods::SceneSdf& scene, uint32_t nx, uint32_t ny) {
  return hwods::TileGrid::build(
      scene.tank_size, nx, ny, [&scene](std::array<float, 2> min, std::array<float, 2> max) {
        // Check 4 corners, center, and half-diagonal distance so thin/small obstacles are not missed.
        const std::array<float, 2> c{0.5f * (min[0] + max[0]), 0.5f * (min[1] + max[1])};
        const float half_diag = 0.5f * std::hypot(max[0] - min[0], max[1] - min[1]);
        if (scene.obstacle_distance(c) <= half_diag) return true;
        const std::array<std::array<float, 2>, 4> corners{{
            min,
            {max[0], min[1]},
            {min[0], max[1]},
            max,
        }};
        for (const auto& p : corners) {
          if (scene.obstacle_distance(p) <= 0.f) return true;
        }
        return false;
      });
}

struct AblationRow {
  uint32_t walks_per_bucket = 0;
  uint32_t tile_res = 0;
  uint32_t interface_count = 0;
  uint32_t unique_slots = 0;
  float min_pivot = 0.f;
  float rmse_hybrid = 0.f;
  float rmse_wos = 0.f;
  float ratio = 0.f;
  float steps_pass_a = 0.f;
  float steps_pass_c = 0.f;
  float steps_wos = 0.f;
  bool pass_b_ok = false;
};

}  // namespace

int main(int argc, char** argv) {
  uint32_t walks_per_pixel = 32;
  uint32_t res = 32;
  float k = 2.0f;
  uint32_t seed = 1;
  std::string csv_path = "build/ablation.csv";

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto next_arg = [&](const char* name) -> const char* {
      if (i + 1 >= argc) {
        std::cerr << "Missing value for " << name << "\n";
        std::exit(1);
      }
      return argv[++i];
    };
    if (arg == "--pass-c-walks") {
      walks_per_pixel = static_cast<uint32_t>(std::stoul(next_arg("--pass-c-walks")));
    } else if (arg == "--res") {
      res = static_cast<uint32_t>(std::stoul(next_arg("--res")));
    } else if (arg == "--k") {
      k = std::stof(next_arg("--k"));
    } else if (arg == "--seed") {
      seed = static_cast<uint32_t>(std::stoul(next_arg("--seed")));
    } else if (arg == "--csv") {
      csv_path = next_arg("--csv");
    } else if (arg == "--help" || arg == "-h") {
      print_usage(argv[0]);
      return 0;
    } else {
      std::cerr << "Unknown option: " << arg << "\n";
      print_usage(argv[0]);
      return 1;
    }
  }

  const std::array<float, 2> tank{1.f, 1.f};
  const hwods::SceneSdf scene = hwods::make_example_scene(tank[0], tank[1]);

  hwods::WalkConfig cfg;
  cfg.k = k;
  cfg.helmholtz = (k != 0.f);
  cfg.eps = 1e-4f;
  cfg.max_steps = 64;
  cfg.radius_cap = 0.15f;
  cfg.alpha = 1.f;

  std::cout << "=== Week 4 Ablation & 1.5x RMSE Gate (make_example_scene) ===\n";
  std::cout << "Scene: bitten circle (non-convex) + box + rounded box (" << scene.obstacles.size()
            << " SDF nodes)\n";
  std::cout << "Params: k=" << cfg.k << " radius_cap=" << cfg.radius_cap
            << " eps=" << cfg.eps << " max_steps=" << cfg.max_steps
            << " field=" << res << "x" << res
            << " equal_walks_per_pixel=" << walks_per_pixel
            << " seed=" << seed << "\n\n";

  // 1. FDM ground truth on make_example_scene
  auto fdm = hwods::FdmGrid::zeros(res, res, tank, cfg.k, cfg.alpha);
  hwods::solve_helmholtz_fdm(fdm, &scene);

  const float hx = tank[0] / static_cast<float>(res);
  const float hy = tank[1] / static_cast<float>(res);
  std::vector<std::size_t> water_indices;
  std::vector<hwods::Complex32> fdm_water;
  float field_min = 1e9f;
  float field_max = -1e9f;
  for (uint32_t j = 0; j < res; ++j) {
    const float y = (static_cast<float>(j) + 0.5f) * hy;
    for (uint32_t i = 0; i < res; ++i) {
      const float x = (static_cast<float>(i) + 0.5f) * hx;
      if (scene.obstacle_distance({x, y}) > 0.01f) {
        const std::size_t idx = fdm.idx(i, j);
        water_indices.push_back(idx);
        const auto v = fdm.values[idx];
        fdm_water.push_back(v);
        field_min = std::min(field_min, v.re);
        field_max = std::max(field_max, v.re);
      }
    }
  }

  // 2. Pure Walk on Stars reference at equal walks_per_pixel
  float pure_mean_steps = 0.f;
  const auto pure_field = hwods::estimate_wos_field(
      scene, res, res, cfg, walks_per_pixel, seed, &pure_mean_steps);
  std::vector<hwods::Complex32> pure_water;
  pure_water.reserve(water_indices.size());
  for (std::size_t idx : water_indices) pure_water.push_back(pure_field[idx]);
  const float rmse_pure = hwods::relative_rmse_complex(pure_water, fdm_water);

  // Helper to run one hybrid configuration
  auto run_config = [&](uint32_t walks_bucket, uint32_t tile_n,
                        hwods::TileGrid* out_grid = nullptr,
                        hwods::PassBResult* out_pb = nullptr) -> AblationRow {
    AblationRow row;
    row.walks_per_bucket = walks_bucket;
    row.tile_res = tile_n;
    row.rmse_wos = rmse_pure;
    row.steps_wos = pure_mean_steps;

    const hwods::TileGrid grid = build_scene_grid(scene, tile_n, tile_n);
    row.interface_count = grid.interface_slots;
    row.unique_slots = grid.histogram_slots;

    const hwods::PassAHistogram hist = hwods::build_pass_a_interface_histogram(
        scene, grid, cfg, walks_bucket, seed, nullptr, &row.steps_pass_a);
    const hwods::PassBResult pb = hwods::solve_pass_b(hist);
    row.pass_b_ok = pb.ok;
    row.min_pivot = pb.min_pivot;

    if (pb.ok) {
      const hwods::PassCField field = hwods::evaluate_pass_c_field(
          scene, grid, pb.interface_values, res, res, cfg, walks_per_pixel, seed);
      row.steps_pass_c = field.mean_steps;

      std::vector<hwods::Complex32> hyb_water;
      hyb_water.reserve(water_indices.size());
      for (std::size_t idx : water_indices) hyb_water.push_back(field.values[idx]);
      row.rmse_hybrid = hwods::relative_rmse_complex(hyb_water, fdm_water);
      row.ratio = row.rmse_hybrid > 1e-12f ? (row.rmse_wos / row.rmse_hybrid) : 0.f;
    }

    if (out_grid) *out_grid = grid;
    if (out_pb) *out_pb = pb;
    return row;
  };

  // 3. Ablation sweeps:
  //    (a) walks/bucket {64, 256, 1024} at 4x4
  //    (b) tiles {4, 8, 16} at 256 walks/bucket
  std::vector<AblationRow> rows;
  hwods::TileGrid gate_grid;
  hwods::PassBResult gate_pb;

  rows.push_back(run_config(64, 4));
  rows.push_back(run_config(256, 4, &gate_grid, &gate_pb));
  rows.push_back(run_config(1024, 4));
  rows.push_back(run_config(256, 8));
  rows.push_back(run_config(256, 16));

  std::cout << std::fixed;
  std::cout << "walks/bkt  tiles    N  uniq   min_pivot   hyb_RMSE   wos_RMSE   ratio   steps(A/C/WoS)\n";
  for (const auto& r : rows) {
    std::cout << std::setw(9) << r.walks_per_bucket << "  "
              << std::setw(2) << r.tile_res << "x" << std::left << std::setw(2) << r.tile_res
              << std::right << " "
              << std::setw(4) << r.interface_count << "  "
              << std::setw(4) << r.unique_slots << "  "
              << std::scientific << std::setprecision(2) << std::setw(10) << r.min_pivot << "  "
              << std::fixed << std::setprecision(5)
              << std::setw(9) << r.rmse_hybrid << "  "
              << std::setw(9) << r.rmse_wos << "  "
              << std::setprecision(2) << std::setw(6) << r.ratio << "x  "
              << std::setprecision(2)
              << r.steps_pass_a << " / " << r.steps_pass_c << " / " << r.steps_wos << "\n";
  }

  // 4. Write CSV for Pass D ErrorPlot (walks,tiles,rmse_hybrid,rmse_wos,ratio)
  {
    const std::filesystem::path p(csv_path);
    if (p.has_parent_path()) {
      std::filesystem::create_directories(p.parent_path());
    }
    std::ofstream out(csv_path);
    if (out) {
      out << "walks,tiles,rmse_hybrid,rmse_wos,ratio\n";
      out << std::fixed << std::setprecision(6);
      for (const auto& r : rows) {
        out << r.walks_per_bucket << "," << r.tile_res << "," << r.rmse_hybrid << ","
            << r.rmse_wos << "," << r.ratio << "\n";
      }
      std::cout << "\nWrote ablation CSV: " << csv_path << "\n";
    } else {
      std::cerr << "Warning: failed to write " << csv_path << "\n";
    }
  }

  // 5. Mean |dn u| / range(u) on all 3 bodies of make_example_scene (bitten circle, box, rounded box)
  constexpr float delta = 0.015f;
  constexpr uint32_t dn_walks = 256;
  std::vector<float> bitten_dns;
  std::vector<float> box_dns;
  std::vector<float> rounded_dns;
  std::vector<float> all_dns;

  auto sample_dn = [&](std::array<float, 2> bp, uint32_t sample_id, std::vector<float>& dst) {
    const auto q = scene.query(bp, cfg.eps);
    const auto n = q.gradient;
    const std::array<float, 2> p_near{bp[0] + n[0] * 1e-3f, bp[1] + n[1] * 1e-3f};
    const std::array<float, 2> p_far{bp[0] + n[0] * delta, bp[1] + n[1] * delta};
    const auto u0 = hwods::estimate_pass_c_at_point(
        scene, gate_grid, gate_pb.interface_values, p_near, cfg, dn_walks,
        seed + 20000u + sample_id);
    const auto u1 = hwods::estimate_pass_c_at_point(
        scene, gate_grid, gate_pb.interface_values, p_far, cfg, dn_walks,
        seed + 20000u + sample_id);
    const float dn = std::fabs(u1.re - u0.re) / delta;
    dst.push_back(dn);
    all_dns.push_back(dn);
  };

  uint32_t sid = 0;
  // Bitten circle: outer arc + concave cutter bite arc
  const std::array<float, 2> circle_c{0.3f, 0.5f};
  constexpr float circle_r = 0.12f;
  const std::array<float, 2> cutter_c{0.12f, 0.32f};
  constexpr float cutter_r = 0.2f;
  constexpr float pi = std::numbers::pi_v<float>;
  const float cdx = cutter_c[0] - circle_c[0];
  const float cdy = cutter_c[1] - circle_c[1];
  const float center_dist = std::hypot(cdx, cdy);
  const float toward_cutter = std::atan2(cdy, cdx);
  const float chord_c =
      (center_dist * center_dist + circle_r * circle_r - cutter_r * cutter_r) /
      (2.f * center_dist);
  const float alpha_arc = std::acos(chord_c / circle_r);
  const float arc0 = toward_cutter + alpha_arc;
  const float arc1 = toward_cutter - alpha_arc + 2.f * pi;
  for (int s = 0; s < 12; ++s) {
    const float t = (static_cast<float>(s) + 0.5f) / 12.f;
    const float theta = arc0 + (arc1 - arc0) * t;
    sample_dn({circle_c[0] + circle_r * std::cos(theta),
               circle_c[1] + circle_r * std::sin(theta)},
              sid++, bitten_dns);
  }
  const float chord_cut =
      (center_dist * center_dist + cutter_r * cutter_r - circle_r * circle_r) /
      (2.f * center_dist);
  const float beta_arc = std::acos(chord_cut / cutter_r);
  const float toward_circle = std::atan2(-cdy, -cdx);
  for (int s = 0; s < 8; ++s) {
    const float t = (static_cast<float>(s) + 0.5f) / 8.f;
    const float theta = (toward_circle - beta_arc) + (2.f * beta_arc) * t;
    sample_dn({cutter_c[0] + cutter_r * std::cos(theta),
               cutter_c[1] + cutter_r * std::sin(theta)},
              sid++, bitten_dns);
  }

  // Box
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

  // Rounded box
  const std::array<float, 2> round_c{0.7f, 0.12f};
  const std::array<float, 2> round_he{0.08f, 0.05f};
  constexpr float round_r = 0.03f;
  const float outer_x = round_he[0] + round_r;
  const float outer_y = round_he[1] + round_r;
  for (int s = 0; s < 4; ++s) {
    const float t = (static_cast<float>(s) + 0.5f) / 4.f;
    const float x = round_c[0] - round_he[0] + 2.f * round_he[0] * t;
    const float y = round_c[1] - round_he[1] + 2.f * round_he[1] * t;
    sample_dn({x, round_c[1] - outer_y}, sid++, rounded_dns);
    sample_dn({x, round_c[1] + outer_y}, sid++, rounded_dns);
    sample_dn({round_c[0] - outer_x, y}, sid++, rounded_dns);
    sample_dn({round_c[0] + outer_x, y}, sid++, rounded_dns);
  }

  std::cout << std::fixed << std::setprecision(5);
  std::cout << "\n--- Boundary Zero-Neumann Check (256 walks/bucket, 4x4) ---\n";
  std::cout << "  Mean |dn u| / range(u) [bitten circle] = "
            << hwods::mean_normal_derivative_over_range(bitten_dns, field_min, field_max)
            << " (" << bitten_dns.size() << " pts)\n";
  std::cout << "  Mean |dn u| / range(u) [box]           = "
            << hwods::mean_normal_derivative_over_range(box_dns, field_min, field_max)
            << " (" << box_dns.size() << " pts)\n";
  std::cout << "  Mean |dn u| / range(u) [rounded box]   = "
            << hwods::mean_normal_derivative_over_range(rounded_dns, field_min, field_max)
            << " (" << rounded_dns.size() << " pts)\n";
  std::cout << "  Mean |dn u| / range(u) [combined]      = "
            << hwods::mean_normal_derivative_over_range(all_dns, field_min, field_max)
            << " (FDM range [" << field_min << ", " << field_max << "])\n";

  // Gate: 256 walks/bucket, 4x4 must achieve ratio >= 1.5
  const AblationRow& gate_row = rows[1];
  std::cout << "\n--- Gate (256 walks/bucket, 4x4, equal " << walks_per_pixel
            << " walks/px) ---\n";
  std::cout << "  RMSE ratio (pure WoS / hybrid) = " << std::setprecision(3) << gate_row.ratio
            << "x  " << (gate_row.pass_b_ok && gate_row.ratio >= 1.5f ? "[PASS >= 1.5x]"
                                                                      : "[FAIL < 1.5x]")
            << "\n";

  if (!gate_row.pass_b_ok || gate_row.ratio < 1.5f) {
    return 1;
  }
  return 0;
}
