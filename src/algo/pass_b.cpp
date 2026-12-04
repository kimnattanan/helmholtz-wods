#include "hwods/algo/pass_b.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <utility>
#include <vector>

namespace hwods {
namespace {

constexpr double kPivotEps = 1e-12;

bool is_finite_complex(Complex32 c) {
  return std::isfinite(c.re) && std::isfinite(c.im);
}

bool is_finite_complex(std::complex<double> c) {
  return std::isfinite(c.real()) && std::isfinite(c.imag());
}

}  // namespace

PassBResult solve_pass_b(const PassAHistogram& hist) {
  PassBResult result;
  const std::size_t n = static_cast<std::size_t>(hist.slot_count);
  if (n == 0) {
    result.ok = true;
    return result;
  }
  if (hist.q.size() != n * n || hist.b.size() != n) {
    return result;
  }

  std::vector<std::complex<double>> a(n * n);
  std::vector<std::complex<double>> rhs(n);

  for (std::size_t s = 0; s < n; ++s) {
    if (!is_finite_complex(hist.b[s])) return result;
    rhs[s] = {static_cast<double>(hist.b[s].re), static_cast<double>(hist.b[s].im)};
    for (std::size_t t = 0; t < n; ++t) {
      const Complex32 q_st = hist.q[s * n + t];
      if (!is_finite_complex(q_st)) return result;
      const std::complex<double> q_val(static_cast<double>(q_st.re),
                                       static_cast<double>(q_st.im));
      const std::complex<double> identity = (s == t) ? std::complex<double>(1.0, 0.0)
                                                     : std::complex<double>(0.0, 0.0);
      a[s * n + t] = identity - q_val;
    }
  }

  double min_pivot = std::numeric_limits<double>::infinity();

  // Complex Gaussian elimination with partial pivoting.
  for (std::size_t col = 0; col < n; ++col) {
    std::size_t pivot = col;
    double best = std::abs(a[col * n + col]);
    for (std::size_t row = col + 1; row < n; ++row) {
      const double mag = std::abs(a[row * n + col]);
      if (mag > best) {
        best = mag;
        pivot = row;
      }
    }

    if (!std::isfinite(best) || best < kPivotEps) {
      result.min_pivot = std::isfinite(best) ? static_cast<float>(best) : 0.f;
      return result;
    }
    min_pivot = std::min(min_pivot, best);

    if (pivot != col) {
      for (std::size_t c = col; c < n; ++c) {
        std::swap(a[col * n + c], a[pivot * n + c]);
      }
      std::swap(rhs[col], rhs[pivot]);
    }

    const std::complex<double> diag = a[col * n + col];
    for (std::size_t row = col + 1; row < n; ++row) {
      const std::complex<double> factor = a[row * n + col] / diag;
      if (factor.real() == 0.0 && factor.imag() == 0.0) continue;
      a[row * n + col] = {0.0, 0.0};
      for (std::size_t c = col + 1; c < n; ++c) {
        a[row * n + c] -= factor * a[col * n + c];
      }
      rhs[row] -= factor * rhs[col];
    }
  }

  // Back substitution.
  std::vector<std::complex<double>> u(n, {0.0, 0.0});
  for (std::size_t row = n; row-- > 0;) {
    const std::complex<double> diag = a[row * n + row];
    if (!is_finite_complex(diag) || std::abs(diag) < kPivotEps) {
      return result;
    }
    std::complex<double> sum = rhs[row];
    for (std::size_t c = row + 1; c < n; ++c) {
      sum -= a[row * n + c] * u[c];
    }
    u[row] = sum / diag;
    if (!is_finite_complex(u[row])) {
      return result;
    }
  }

  result.interface_values.resize(n);
  for (std::size_t s = 0; s < n; ++s) {
    result.interface_values[s] = Complex32{
        static_cast<float>(u[s].real()),
        static_cast<float>(u[s].imag()),
    };
    if (!is_finite_complex(result.interface_values[s])) {
      result.interface_values.clear();
      return result;
    }
  }

  // Compute relative residual ||(I - Q)u - b||_2 / max(||b||_2, 1e-12).
  double res_norm_sq = 0.0;
  double b_norm_sq = 0.0;
  for (std::size_t s = 0; s < n; ++s) {
    std::complex<double> au{0.0, 0.0};
    for (std::size_t t = 0; t < n; ++t) {
      const Complex32 q_st = hist.q[s * n + t];
      const std::complex<double> q_val(static_cast<double>(q_st.re),
                                       static_cast<double>(q_st.im));
      const std::complex<double> identity = (s == t) ? std::complex<double>(1.0, 0.0)
                                                     : std::complex<double>(0.0, 0.0);
      const std::complex<double> u_t(static_cast<double>(result.interface_values[t].re),
                                     static_cast<double>(result.interface_values[t].im));
      au += (identity - q_val) * u_t;
    }
    const std::complex<double> b_s(static_cast<double>(hist.b[s].re),
                                   static_cast<double>(hist.b[s].im));
    res_norm_sq += std::norm(au - b_s);
    b_norm_sq += std::norm(b_s);
  }

  result.min_pivot = static_cast<float>(min_pivot);
  result.relative_residual =
      static_cast<float>(std::sqrt(res_norm_sq) / std::max(std::sqrt(b_norm_sq), 1e-12));
  result.ok = true;
  return result;
}

}  // namespace hwods
