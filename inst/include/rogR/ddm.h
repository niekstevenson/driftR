#pragma once
#include "wiener.h"
#include <cstddef>
#include <limits>

namespace rogr {
namespace detail {

// Positive half of the Gauss-Legendre rules for the mean on [-1,1].
struct Node {
  double x, weight;
};
inline constexpr Node nodes[] = {
    // 2 points
    {0.57735026918962573, 0.50000000000000011},
    // 3 points
    {0.7745966692414834, 0.27777777777777762},
    {0, 0.44444444444444442},
    // 4 points
    {0.86113631159405257, 0.17392742256872687},
    {0.33998104358485631, 0.32607257743127305},
    // 5 points
    {0.90617984593866396, 0.1184634425280945},
    {0.53846931010568311, 0.23931433524968324},
    {0, 0.28444444444444444},
    // 6 points
    {0.93246951420315205, 0.085662246189585248},
    {0.66120938646626459, 0.1803807865240693},
    {0.23861918608319693, 0.23395696728634563},
    // 8 points
    {0.96028985649753629, 0.050614268145188088},
    {0.79666647741362684, 0.11119051722668723},
    {0.52553240991632899, 0.15685332293894369},
    {0.18343464249564981, 0.181341891689181},
    // 12 points
    {0.98156063424671924, 0.023587668193255917},
    {0.9041172563704748, 0.053469662997659088},
    {0.76990267419430469, 0.080039164271673166},
    {0.58731795428661748, 0.10158371336153292},
    {0.36783149899818018, 0.11674626826917739},
    {0.12523340851146894, 0.12457352290670144},
    // 16 points
    {0.98940093499164994, 0.013576229705877029},
    {0.9445750230732326, 0.031126761969323888},
    {0.86563120238783176, 0.047579255841246448},
    {0.755404408355003, 0.062314485627766973},
    {0.61787624440264377, 0.07479799440828841},
    {0.45801677765722737, 0.084578259697501282},
    {0.28160355077925892, 0.091301707522461806},
    {0.095012509837637441, 0.094725305227534237},
};
inline constexpr int offset[] = {0, 0, 0, 1, 3, 5, 8, 0, 11, 0, 0, 0, 15, 0, 0, 0, 21};

template <bool G, class F> inline Score<G> average(int n, F fn) {
  const auto *p = nodes + offset[n];
  Score<G> sum;
  for (int i = 0; i < n / 2; i++) {
    double x = p[i].x;
    sum.add(fn(-x), p[i].weight);
    sum.add(fn(x), p[i].weight);
  }
  if (n & 1) sum.add(fn(0.), p[n / 2].weight);
  return sum;
}

// d measures variation across a panel in units of the local decay scale.
// These orders were calibrated on log densities and scores together.
struct Precision {
  double tol;
  int order(double d) const {
    if (tol >= 1e-2) return d < 1 ? 2 : d < 2 ? 3 : d < 3 ? 4 : d < 4.5 ? 5 : d < 7 ? 6 : 8;
    if (tol >= 1e-4)
      return d < 1.4 ? 3 : d < 2.7 ? 4 : d < 3.7 ? 5 : d < 5.2 ? 6 : d < 8 ? 8 : 12;
    if (tol >= 1e-7) return d < 1 ? 5 : d < 2 ? 6 : d < 4.5 ? 8 : d < 7 ? 12 : 16;
    return d < 2 ? 8 : d < 4.5 ? 12 : 16;
  }
};

template <bool G, class F> inline Score<G> spatial(double w, double z, int n, F fn) {
  return average<G>(n, [&](double x) {
    auto v = fn(w + z * .5 * x);
    if constexpr (G) v.z = v.w * (.5 * x);
    return v;
  });
}

// Subdivide steep integrands. A width derivative also moves each panel centre.
template <bool G, class F>
Score<G> panels(double w, double z, double width, double d, Precision prec, F fn) {
  if (d <= 8 && width == z) return spatial<G>(w, z, prec.order(d), fn);
  int count = 1 + int(std::min(256., d / 8));
  int n = prec.order(d / count);
  double r = width / count;
  Score<G> sum;
  for (int j = 0; j < count; j++) {
    auto v = spatial<G>(w - .5 * z + r * (j + .5), r, n, fn);
    if constexpr (G) v.z = (r / z) * v.z + ((j + .5) * r / z - .5) * v.w;
    sum.add(v, r / z);
  }
  return sum;
}

// The CDF is smooth even when the time interval reaches zero. In the
// far tail only starting points near the lower end can contribute.
template <bool G> Score<G> start_cdf(Model m, double t, double w, double z, Precision prec) {
  if (z == 0) return cdf<G>(m, t, w);
  double L = w - z * .5;
  double scale = t * (1 + m.s * m.s * t), centre = L + m.b * t;

  double slope = centre / scale;
  double extent = std::max(slope - std::abs(m.b), 0.);
  double width = std::min(z, std::abs(m.b) * t + 10 * std::sqrt(scale));
  if (extent * width > 48) width = 48 / extent;
  double d = width * std::max({slope, 1 / std::sqrt(t) + std::abs(m.b) + m.s, 2 * m.b});
  if (1 - L - width < 2 * t && t < .16) d = std::max(d, 1.5 * width / t);
  if (t > .5) d = std::max(d, pi * width);
  return panels<G>(w, z, width, 1.55 * d, prec, [&](double x) { return cdf<G>(m, t, x); });
}

template <bool G> inline Score<G> slice(Model m, double t, double w, double z, Precision prec) {
  if (z == 0) return point<G>(m, t, w);
  double s2 = m.s * m.s;
  if (t < .27) {
    // Narrow windows lose digits in differences of normal moments.
    if (z > .0005 || z > .01 * std::sqrt(t) || z * w > .1 * t)
      return gaussian_moments<G>(m, t, w, z);
    return spatial<G>(w, z, prec.order(0), [&](double x) { return point<G>(m, t, x); });
  }
  double d = z * (pi + (std::abs(m.b - s2 * w) + s2 * .5 * z) / (1 + s2 * t));

  Harmonics series(t);
  return panels<G>(w, z, z, d, prec, [&](double x) { return series.at<G>(m, t, x); });
}

// Average over sqrt(time) to resolve short-time curvature. Differentiating
// the integral directly avoids loss of precision for narrow time intervals.
template <bool G, bool ramp = false, class F>
Score<G> time_panels(Model m, double t, double w, double z, double l, double h, Precision prec,
                     F fn, bool *split = nullptr) {
  Score<G> sum;
  double left = l;
  double s2 = m.s * m.s, x = w - .5 * z;
  do {
    double invd = 1 / (1 + s2 * left);
    double drift = (std::abs(m.b - s2 * w) + s2 * .5 * z) * invd;
    double rate = hpi + .5 * (drift * drift + s2 * invd);
    // Bound the time ratio and the exponential decay across each panel.
    double step = std::min(4. * left, 7 / rate);
    if constexpr (ramp) {
      // A short deadline can leave appreciable mass only at its upper end.
      step = std::min(step, 12 * left * left / (x * x));
    }
    bool last = t - left <= step;
    double right = last ? t : left + step, dt = left == l && last ? h : right - left;
    double r = std::sqrt(left / right);
    double d = std::max(1.15 * dt * rate, dt / right * std::max(6., .5 * x * x / right));
    int n = prec.order(d + (left < .3 * right ? 1 : 0));
    auto a = average<G>(n, [&](double q) {
      double f = .5 * (1 + r + q * (1 - r));
      auto v = slice<G>(m, right * f * f, w, z, prec);
      fn(v, right * f * f, (t - right) + .5 * (1 - q) * (1 + f) * dt / (1 + r));
      v.scale(2 * f / (1 + r));
      return v;
    });
    sum.add(a, dt / h);
    if (last || right <= left) break;
    left = right;
  } while ((left - l) * hpi < 48); // Remaining first harmonic below exp(-48).
  if (split) *split = left > l;
  return sum;
}

template <bool G>
Score<G> time_average(Model m, double t, double w, double z, double h, Precision prec) {
  double l = t - h;
  bool split;
  auto sum = time_panels<G>(
      m, t, w, z, l, h, prec,
      [&](Score<G> &v, double, double delay) {
        if constexpr (G) v.h = v.t * delay / h;
      },
      &split);
  if constexpr (G) {
    // For wide windows with several panels, the integral of -f' can
    // nearly cancel. The endpoint identity then gives a more precise score.
    if (split && h > .1 * t) {
      const double lo = slice<G>(m, l, w, z, prec).f;
      sum.t = (lo - slice<G>(m, t, w, z, prec).f) / h;
      sum.h = (lo - sum.f) / h;
    }
  }
  return sum;
}

template <bool G>
Score<G> evaluate(Model &m, double t, double w, double z, double h, Precision prec) {
  double l = t - h, b = std::abs(m.b), L = w - .5 * z;
  bool fixed = m.s == 0;
  if (l > .15 && fixed && (z == 0 || z > .0005)) {
    m.shift = -(hpi + .5 * b * b) * l;
    return fixed_long<G>(m, t, w, z, h);
  }
  // Factor out the dominant exponential before it can underflow.
  double dist = L - b * t;
  bool early = dist > 0 && dist * dist > 12 * t * (1 + m.s * m.s * t);
  if (early)
    m.shift = -.5 * (L + m.b * t) * (L + m.b * t) / (t * (1 + m.s * m.s * t));
  else if (h == 0)
    m.shift = -hpi * l - .5 * b * b * l / (1 + m.s * m.s * l);
  if (h == 0) {
    auto y = slice<G>(m, t, w, z, prec);
    y.h = .5 * y.t;
    return y;
  }

  // Endpoint differences work best on wide intervals. Very small nonzero
  // drift causes cancellation in the spatial antiderivative.
  bool both = fixed && z > .0005 && (b == 0 || b > .02) && !early;
  double fraction = both ? .05 : (z == 0 ? .10 : .94);
  bool use_mass = early ? (h > .01 * t || h * L * L > t * t) : t < .5 && h > fraction * t;
  if (use_mass || l <= 0 || (l < .05 && l < 0.06 * t)) {
    auto F = [&](double u) {
      if (both && t < .5) return fixed_cdf<G>(m, u, w, z);
      return start_cdf<G>(m, u, w, z, prec);
    };

    // For long intervals use images only up to 2, then integrate the tail.
    double hi = std::min(t, 2.);
    auto a = F(hi);
    Score<G> c;
    if (l > 0) {
      // Ignore the lower endpoint only beyond ten Gaussian SDs.
      double v = L - b * l;
      if (v <= 0 || v * v <= (100 - 2 * m.shift) * l * (1 + m.s * m.s * l)) c = F(l);
    }

    a.add(c, -1);
    a.scale(1 / h);

    // If both CDFs have saturated, integrate the density instead.
    if (l <= 0 || early || (a.f > 1e-5 && a.f * h > .05 * c.f)) {
      if (t > hi) {
        a.add(time_average<G>(m, t, w, z, t - hi, prec), (t - hi) / h);
        if constexpr (G) a.t = (-c.t - slice<G>(m, t, w, z, prec).f) / h;
      }
      if constexpr (G) a.h = (-c.t - a.f) / h;
      return a;
    }
  }
  if (!early) m.shift = -hpi * l - .5 * b * b * l / (1 + m.s * m.s * l);
  return time_average<G>(m, t, w, z, h, prec);
}

// Chain rule back to the seven model parameters. 'scale' collects the
// change in the time coordinates when boundary separation changes.
template <bool G>
inline void scores(const Score<G> &y, Model m, double a, double sign, double u, double scale,
                   double jac, double *grad, std::ptrdiff_t stride) {
  if constexpr (G) {
    double inv = 1 / y.f;
    grad[0] = (jac + (m.b * y.b + m.s * y.s + 2 * scale) * inv) / a;
    grad[stride] = sign * a * y.b * inv;
    grad[2 * stride] = u * y.t * inv;
    grad[3 * stride] = sign * y.w * inv;
    grad[4 * stride] = a * y.s * inv;
    grad[5 * stride] = y.z * inv;
    grad[6 * stride] = u * y.h * inv;
  }
}

// Add two alternative events, weighting their log scores by posterior event probability.
template <bool G>
inline double log_add(double a, double b, double *ga, const double *gb, std::ptrdiff_t stride) {
  if (b == -INFINITY) return a;
  if (a == -INFINITY) {
    if constexpr (G)
      for (int j = 0; j < 7; ++j) ga[j * stride] = gb[j];
    return b;
  }
  double r = std::exp(-std::abs(a - b));
  if constexpr (G) {
    double u = 1 / (1 + r);
    for (int j = 0; j < 7; ++j) {
      double &g = ga[j * stride];
      g = (a > b ? g + r * gb[j] : gb[j] + r * g) * u;
    }
  }
  return std::max(a, b) + std::log1p(r);
}

// The inputs have been validated at the caller's boundary. The same code
// writes contiguous C++ scores or one row of an R column-major matrix.
template <bool G>
inline double boundary_density(double rt, int response, double a, double v, double t0, double z,
                               double sv, double sz, double st0, bool log_output, double eps,
                               double abs_tol, double rel_tol, double *grad,
                               std::ptrdiff_t stride) {
  if (rt <= t0) {
    if constexpr (G)
      for (int j = 0; j < 7; ++j) grad[j * stride] = std::numeric_limits<double>::quiet_NaN();
    return log_output ? -std::numeric_limits<double>::infinity() : 0.;
  }
  // Reflect upper responses and work at unit boundary separation.
  double sign = response == 1 ? 1. : -1., w = response == 1 ? z : 1 - z;
  double u = 1 / (a * a), t = (rt - t0) * u, h = st0 * u;
  Model m{v * a * sign, sv * a, eps};
  Score<G> y;
  if (sz == 0 && st0 == 0) {
    y = point<G, true>(m, t, w);
    if constexpr (G) y.h = .5 * y.t;
  } else {
    // A uniform time average cannot exceed 1/st0. With positive minimum
    // decision time l, the one-boundary density is also bounded by
    // 1/(sqrt(2*pi) a^2 l^(3/2)). Convert the absolute target accordingly.
    double tol = std::max(rel_tol, abs_tol * st0);
    if (abs_tol > rel_tol && t > h)
      tol = std::max(tol, abs_tol * (t - h) * std::sqrt(t - h) / (u * inv_sqrt_2pi));
    y = evaluate<G>(m, t, w, sz, h, Precision{tol});
  }
  scores(y, m, a, sign, u, t * y.t - h * y.h, -2, grad, stride);
  return log_output ? std::log(y.f * u) + m.shift : y.f * u * std::exp(m.shift);
}

template <bool G>
inline double density(double rt, int response, double a, double v, double t0, double z, double sv,
                      double sz, double st0, bool log_output, double eps, double abs_tol,
                      double rel_tol, double *grad, std::ptrdiff_t stride) {
  if (response)
    return boundary_density<G>(rt, response, a, v, t0, z, sv, sz, st0, log_output, eps, abs_tol,
                               rel_tol, grad, stride);
  double g[7];
  double lo = boundary_density<G>(rt, 1, a, v, t0, z, sv, sz, st0, true, eps, abs_tol, rel_tol,
                                  grad, stride);
  double hi =
      boundary_density<G>(rt, 2, a, v, t0, z, sv, sz, st0, true, eps, abs_tol, rel_tol, g, 1);
  double p = log_add<G>(lo, hi, grad, g, stride);
  return log_output ? p : std::exp(p);
}
} // namespace detail

// One trial with diffusion SD 1. Use 1 for lower, 2 for upper and 0 for either.
// If supplied, score points to seven doubles in a, v, t0, z, sv, sz, st0 order.
inline double log_density(double rt, int response, double a, double v, double t0, double z,
                          double sv = 0, double sz = 0, double st0 = 0, double *score = nullptr) {
  constexpr double eps = 26.72326583694641; // 6 - log(1e-9)
  if (score)
    return detail::density<true>(rt, response, a, v, t0, z, sv, sz, st0, true, eps, 1e-12, 1e-3,
                                 score, 1);
  return detail::density<false>(rt, response, a, v, t0, z, sv, sz, st0, true, eps, 1e-12, 1e-3,
                                nullptr, 1);
}
} // namespace rogr
