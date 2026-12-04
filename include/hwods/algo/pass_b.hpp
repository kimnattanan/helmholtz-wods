#pragma once

#include "hwods/algo/walk_on_stars.hpp"
#include "hwods/eval/fdm.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace hwods {

static_assert(sizeof(Complex32) == 8,
              "Complex32 must match GLSL std430 vec2 for Pass C InterfaceValues SSBO");

struct PassBResult {
  /// Solved complex interface values u[0..slot_count-1], indexed by histogram_slot.
  /// Layout matches `layout(std430, binding = 2) readonly buffer InterfaceValues { vec2 u_interface[]; };`.
  std::vector<Complex32> interface_values;
  /// True if (I - Q) u = b was non-singular and produced finite interface values.
  bool ok = false;
  /// Smallest pivot magnitude encountered during Gaussian elimination.
  float min_pivot = 0.f;
  /// Relative residual ||(I - Q)u - b||_2 / max(||b||_2, 1e-12) using the returned float values.
  float relative_residual = 0.f;
};

/// Pass B (CPU): assemble dense (I - Q) and solve the complex linear system (I - Q) u = b
/// via Gaussian elimination with partial pivoting.
PassBResult solve_pass_b(const PassAHistogram& hist);

/// Unpack GPU Pass A fixed-point histogram bins (`slot_count * (slot_count + 1)` elements,
/// row `s` storing `Q[s, 0..slot_count-1]` followed by `b[s]`, each scaled by `fixed_scale`
/// and accumulated over `walks_per_bucket` walks) into a normalized PassAHistogram.
/// Works with any bin struct exposing `.re` and `.im` (e.g., `PassABin`).
template <typename Bin>
PassAHistogram unpack_pass_a_fixed_bins(const std::vector<Bin>& bins,
                                        uint32_t slot_count,
                                        uint32_t walks_per_bucket,
                                        float fixed_scale = 1e6f) {
  PassAHistogram hist;
  hist.slot_count = slot_count;
  const std::size_t s_count = static_cast<std::size_t>(slot_count);
  hist.q.assign(s_count * s_count, Complex32::zero());
  hist.b.assign(s_count, Complex32::zero());

  const std::size_t expected_bins = s_count * (s_count + 1u);
  if (slot_count == 0u || walks_per_bucket == 0u || fixed_scale == 0.f ||
      bins.size() < expected_bins) {
    return hist;
  }

  const float inv_scale = 1.f / (fixed_scale * static_cast<float>(walks_per_bucket));
  const std::size_t row_stride = s_count + 1u;
  for (std::size_t s = 0; s < s_count; ++s) {
    for (std::size_t t = 0; t < s_count; ++t) {
      const auto& bin = bins[s * row_stride + t];
      hist.q[s * s_count + t] = Complex32{
          static_cast<float>(bin.re) * inv_scale,
          static_cast<float>(bin.im) * inv_scale,
      };
    }
    const auto& b_bin = bins[s * row_stride + s_count];
    hist.b[s] = Complex32{
        static_cast<float>(b_bin.re) * inv_scale,
        static_cast<float>(b_bin.im) * inv_scale,
    };
  }
  return hist;
}

}  // namespace hwods
