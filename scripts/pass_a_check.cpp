#include "hwods/algo/sdf.hpp"
#include "hwods/algo/tiles.hpp"
#include "hwods/algo/walk_on_stars.hpp"
#include "hwods/eval/laplace.hpp"

#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {

void print_usage(const char* prog) {
  std::cout << "Usage: " << prog << " [options]\n"
            << "  --walks <N>      walks per bucket (default: 64)\n"
            << "  --seed <S>       base uint32 seed0 (default: 42)\n"
            << "  --k <K>          wavenumber k (default: 2.0)\n"
            << "  --radius-cap <R> max star radius (default: 0.15)\n"
            << "  --max-steps <M>  max steps per walk (default: 64)\n"
            << "  --nx <N>         tile grid nx (default: 4)\n"
            << "  --ny <N>         tile grid ny (default: 4)\n"
            << "  --laplace        disable Helmholtz 1/J0 weights (k = 0)\n"
            << "  --help           show this help\n";
}

}  // namespace

int main(int argc, char** argv) {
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
    } else if (arg == "--seed") {
      seed0 = static_cast<uint32_t>(std::stoul(next_arg("--seed")));
    } else if (arg == "--k") {
      cfg.k = std::stof(next_arg("--k"));
    } else if (arg == "--radius-cap") {
      cfg.radius_cap = std::stof(next_arg("--radius-cap"));
    } else if (arg == "--max-steps") {
      cfg.max_steps = static_cast<uint32_t>(std::stoul(next_arg("--max-steps")));
    } else if (arg == "--nx") {
      nx = static_cast<uint32_t>(std::stoul(next_arg("--nx")));
    } else if (arg == "--ny") {
      ny = static_cast<uint32_t>(std::stoul(next_arg("--ny")));
    } else if (arg == "--laplace") {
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

  const std::array<float, 2> tank{1.f, 1.f};
  const auto scene = hwods::make_circle_box_scene(tank[0], tank[1]);
  const auto grid = hwods::TileGrid::build(tank, nx, ny, [&](auto min, auto max) {
    const std::array<float, 2> c{0.5f * (min[0] + max[0]), 0.5f * (min[1] + max[1])};
    const float half_diag = 0.5f * std::hypot(max[0] - min[0], max[1] - min[1]);
    return scene.obstacle_distance(c) <= half_diag;
  });

  const auto hist =
      hwods::build_pass_a_histogram(scene, grid, cfg, walks_per_bucket, seed0);

  const uint32_t S = hist.slot_count;
  const uint32_t total_bins = S * (S + 1u);

  std::cout << "=== CPU Pass A Co-Edge Walker & Histogram ===\n";
  std::cout << "Scene: circle_box_scene (" << tank[0] << "x" << tank[1]
            << ", obstacles=" << scene.obstacles.size() << ")\n";
  std::cout << "Grid: " << nx << "x" << ny
            << " | co-edges=" << grid.co_edges.size()
            << " | slotted=" << S
            << " | shared-empty=" << (grid.co_edges.size() - S) << "\n";
  std::cout << "Walk: " << (cfg.helmholtz ? "Helmholtz" : "Laplace")
            << " k=" << cfg.k
            << " radius_cap=" << cfg.radius_cap
            << " eps=" << cfg.eps
            << " max_steps=" << cfg.max_steps
            << " walks/bucket=" << walks_per_bucket
            << " seed0=" << seed0 << "\n";
  std::cout << "Histogram bins: " << total_bins << " (" << S << "x" << S
            << " Q + " << S << " b)\n\n";

  // Collect per-slot walk outcome statistics using the exact same seeds.
  struct SlotStats {
    uint32_t coedge_exits = 0;
    uint32_t dirichlet_exits = 0;
    uint32_t none_exits = 0;
    uint32_t total_steps = 0;
    uint32_t source_tile = 0;
    uint32_t start_edge = 0;
    char kind = 'V';
    std::array<float, 2> a{0, 0};
    std::array<float, 2> b{0, 0};
  };
  std::vector<SlotStats> stats(S);

  uint32_t sum_coedge = 0;
  uint32_t sum_dirichlet = 0;
  uint32_t sum_none = 0;
  uint32_t sum_steps = 0;

  for (const auto& edge : grid.co_edges) {
    if (!edge.histogram_slot.has_value()) continue;
    const uint32_t s = *edge.histogram_slot;
    const hwods::TileId src = hwods::source_tile_for_co_edge(grid, edge);
    const hwods::Tile& tile = grid.tiles[src.value];

    auto& st = stats[s];
    st.source_tile = src.value;
    st.kind = (edge.kind == hwods::CoEdgeKind::InteriorHorizontal) ? 'H' : 'V';
    st.a = edge.a;
    st.b = edge.b;
    st.start_edge = (st.kind == 'V')
                        ? (tile.max[0] <= edge.a[0] + cfg.eps ? 1u : 0u)
                        : (tile.max[1] <= edge.a[1] + cfg.eps ? 1u : 0u);

    for (uint32_t w = 0; w < walks_per_bucket; ++w) {
      uint32_t walk_seed = hwods::co_edge_walk_seed(seed0, s, w);
      const auto res = hwods::walk_from_co_edge(scene, grid, edge, src, cfg, walk_seed);
      st.total_steps += res.steps_taken;
      if (res.exit == hwods::CoEdgeExitKind::CoEdge) {
        ++st.coedge_exits;
      } else if (res.exit == hwods::CoEdgeExitKind::Dirichlet) {
        ++st.dirichlet_exits;
      } else {
        ++st.none_exits;
      }
    }
    sum_coedge += st.coedge_exits;
    sum_dirichlet += st.dirichlet_exits;
    sum_none += st.none_exits;
    sum_steps += st.total_steps;
  }

  std::cout << std::fixed << std::setprecision(4);
  std::cout << "--- Slotted Co-Edges & Exit Summary ---\n";
  std::cout << "slot  kind  segment                 tile  start_edge  coedge  dirich  none  avg_steps  sum_Q    b[s]\n";
  for (uint32_t s = 0; s < S; ++s) {
    const auto& st = stats[s];
    float row_q_sum = 0.f;
    for (uint32_t t = 0; t < S; ++t) row_q_sum += hist.q_at(s, t).re;
    const float avg_steps =
        walks_per_bucket > 0
            ? static_cast<float>(st.total_steps) / static_cast<float>(walks_per_bucket)
            : 0.f;
    std::cout << std::setw(4) << s << "  "
              << std::setw(4) << st.kind << "  "
              << "(" << std::setprecision(2) << st.a[0] << "," << st.a[1] << ")->("
              << st.b[0] << "," << st.b[1] << ")  "
              << std::setprecision(4)
              << std::setw(4) << st.source_tile << "  "
              << std::setw(10) << st.start_edge << "  "
              << std::setw(6) << st.coedge_exits << "  "
              << std::setw(6) << st.dirichlet_exits << "  "
              << std::setw(4) << st.none_exits << "  "
              << std::setw(9) << std::setprecision(2) << avg_steps << "  "
              << std::setw(7) << std::setprecision(4) << row_q_sum << "  "
              << "(" << hist.b[s].re << "," << hist.b[s].im << ")\n";
  }

  const uint32_t total_walks = S * walks_per_bucket;
  std::cout << "\nTotals (" << total_walks << " walks): "
            << "coedge=" << sum_coedge
            << " dirichlet=" << sum_dirichlet
            << " none=" << sum_none
            << " avg_steps="
            << std::setprecision(2)
            << (total_walks > 0 ? static_cast<float>(sum_steps) / static_cast<float>(total_walks)
                                : 0.f)
            << "\n\n";

  std::cout << std::defaultfloat << std::setprecision(6);
  std::cout << "--- Histogram Bins (Q[s, 0..S-1] b[s]) ---\n";
  for (uint32_t s = 0; s < S; ++s) {
    for (uint32_t t = 0; t < S; ++t) {
      const auto v = hist.q_at(s, t);
      std::cout << v.re << "," << v.im << " ";
    }
    std::cout << hist.b[s].re << "," << hist.b[s].im << "\n";
  }

  uint32_t nonzero_re_bins = 0;
  uint32_t nonzero_im_bins = 0;
  for (const auto& v : hist.q) {
    if (v.re != 0.f) ++nonzero_re_bins;
    if (v.im != 0.f) ++nonzero_im_bins;
  }
  for (const auto& v : hist.b) {
    if (v.re != 0.f) ++nonzero_re_bins;
    if (v.im != 0.f) ++nonzero_im_bins;
  }
  std::cout << "\nNon-zero real bins: " << nonzero_re_bins << " / " << total_bins
            << " | Non-zero imaginary bins: " << nonzero_im_bins << " / " << total_bins
            << "\n";

  return 0;
}
