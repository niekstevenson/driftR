#pragma once
#include "ddm.h"

namespace rogr {
namespace detail {

// A flat section of the observation window. A uniform time average of a
// first-passage density times its width is exactly the required probability.
template <bool G>
Score<G> flat(Model m, double w, double z, double l, double r, Precision prec, double &scale) {
  Score<G> total;
  auto piece = [&](double left, double right) {
    double d = right - left;
    Model part{m.b, m.s, m.eps};
    auto y = evaluate<G>(part, right, w, z, d, prec);
    double factor = d * std::exp(part.shift - m.shift);
    // d * y.t = f(left) - f(right), y.f + d * y.h = f(left).
    if constexpr (G) scale += factor * (right * y.t - y.f - d * y.h);
    total.add(y, factor);
  };
  if (r <= .3) {
    piece(l, r);
  } else {
    if (l < .15) {
      piece(l, .15);
      l = .15;
    }
    if (m.s == 0 && (z == 0 || z > .0005)) {
      double edge = 0;
      auto y = fixed_long<G, true>(m, l, w, z, 0, r - l, &edge);
      double factor = std::exp(-(hpi + .5 * m.b * m.b) * l - m.shift);
      total.add(y, factor);
      if constexpr (G) scale += factor * (l * y.t + edge);
    } else {
      // Each harmonic decays at least as fast as the first. Bound its
      // additional drift exponent over all starting points and the panel.
      double s2 = m.s * m.s, inv = 1 / (1 + s2 * l);
      double drift = std::max(0., std::abs(m.b - s2 * w) - .5 * s2 * z) * inv;
      double cut = m.eps + 3;
      double rate = hpi + std::max(0., .5 * drift * drift - cut * s2 * inv);
      // A log change of variable turns the leading exponential into a
      // low-degree polynomial, even when the observation has no upper limit.
      double span = std::min(r - l, cut / rate);
      double q = drift + s2 * z * inv;
      double ratio = (hpi + .5 * (q * q + s2 * inv)) / rate;
      if (span * rate < 5 || ratio > 2.5 || prec.tol < 1e-4) {
        piece(l, l + span);
      } else {
        double c = 3 / rate;
        double range = -std::expm1(-span / c);
        int n = prec.order(6 + 2 * (ratio - 1));
        auto tail = average<G>(n, [&](double u) {
          double x = .5 * range * (1 - u);
          auto y = slice<G>(m, l - c * std::log1p(-x), w, z, prec);
          y.scale(c * range / (1 - x));
          return y;
        });
        if constexpr (G) {
          double left = slice<false>(m, l, w, z, prec).f;
          double right = r - l >= cut / rate ? 0. : slice<false>(m, r, w, z, prec).f;
          tail.t = left - right;
          scale += l * tail.t - span * right;
        }
        total.add(tail, 1);
      }
    }
  }
  if constexpr (G) total.h = .5 * total.t;
  return total;
}

// For a decision at t, the admissible delays are [0,h] intersected with
// [L-t,U-t]. The overlap is piecewise linear. Differentiate its moving
// endpoints, so even a steep first-passage density need only be evaluated once.
template <bool G>
Score<G> window(Model &m, double w, double z, double L, double U, double h, Precision prec,
                double &scale) {
  double first = std::max(0., L - h), b = std::abs(m.b), s2 = m.s * m.s, x = w - .5 * z;
  bool fixed = m.s == 0 && (z == 0 || z > .0005);
  if (first >= .15 && fixed) {
    m.shift = -(hpi + .5 * b * b) * first;
    auto y = fixed_long<G, true>(m, L, w, z, h, U - L, &scale);
    if constexpr (G) scale += L * y.t - h * y.h;
    return y;
  }
  if (first > 0) m.shift = -hpi * first - .5 * b * b * first / (1 + s2 * first);
  if (x > b * U && (x - b * U) * (x - b * U) > 12 * U * (1 + s2 * U))
    m.shift = -.5 * (x + m.b * U) * (x + m.b * U) / (U * (1 + s2 * U));

  // For a broad drift distribution its Gaussian factor changes rapidly
  // between the support boundary and the first sine-series panel.
  if (s2 * .15 > 10 && first < .15) prec.tol = std::min(prec.tol, 1.e-6);
  if (h == 0) return flat<G>(m, w, z, L, U, prec, scale);

  double d = std::min(U - L, h), pivot = U - h;
  Score<G> sum;
  auto ramp = [&](double edge, double sign) {
    double offset = sign > 0 ? h - d : 0;
    double right = edge - offset;
    if (!(right > 0 && std::isfinite(right))) return;
    // Below this time even the closest start is deep in the Gaussian tail.
    double k = 2 * (m.eps + 12 - std::min(m.shift, 0.));
    double cutoff = 2 * x * x / (k + 2 * b * x + std::sqrt(k * (k + 4 * x * (b + s2 * x))));
    // Use the known width directly. Subtracting the two endpoints
    // would lose the time derivatives for nearly constant delays.
    double width = std::min(d, right - cutoff);
    if (width <= 0) return;
    double left = std::max(cutoff, right - d);
    // If the start almost touches a boundary, the derivative in w has
    // large cancelling lobes. Integrate the constant weight at zero via
    // the CDF, leaving a factor of t in the numerical integrand.
    bool origin = right <= d && w < .001;
    auto y = time_panels<G, true>(
        m, right, w, z, left, width, prec, [&](Score<G> &v, double t, double delay) {
          double u = (offset + delay) / h;
          double slope = sign * v.f / h;
          v.scale(origin ? sign * t / h : (sign > 0 ? (d - delay) / h : u));
          if constexpr (G) {
            v.t = slope;
            v.h = slope * u;
          }
        });
    if constexpr (G) scale += width * (edge * y.t - h * y.h);
    sum.add(y, width);
    if (origin) {
      double ignored = 0;
      auto base = flat<G>(m, w, z, 0, right, prec, ignored);
      base.t = base.h = 0;
      sum.add(base, sign > 0 ? (d - right) / h : right / h);
    }
  };
  ramp(L, 1);
  double l = std::max(0., std::min(L, pivot)), r = std::max(L, pivot);
  if (r > l) {
    double ignored = 0;
    auto y = flat<G>(m, w, z, l, r, prec, ignored);
    if constexpr (G) {
      y.t = 0;
      y.h = L > pivot ? -y.f / h : 0;
    }
    sum.add(y, d / h);
  }
  ramp(U, -1);
  return sum;
}

template <bool G>
double interval(double lower, double upper, int response, double a, double v, double t0, double z,
                double sv, double sz, double st0, double eps, Precision prec, double *grad,
                std::ptrdiff_t stride) {
  double u = 1 / (a * a), L = std::max(0., (lower - t0) * u), U = (upper - t0) * u;
  if (U <= L || (L == 0 && std::isinf(U) && response == 0)) {
    if constexpr (G)
      for (int j = 0; j < 7; j++) grad[j * stride] = U <= L ? NAN : 0.;
    return U <= L ? -INFINITY : 0.;
  }
  auto side = [&](double sign, double *g, std::ptrdiff_t step) {
    Model m{sign * a * v, a * sv, eps};
    double scale = 0;
    auto y = window<G>(m, sign > 0 ? z : 1 - z, sz, L, U, st0 * u, prec, scale);
    scores(y, m, a, sign, u, scale, 0, g, step);
    return std::log(y.f) + m.shift;
  };
  if (response) return side(response == 1 ? 1. : -1., grad, stride);
  double g[7];
  double lo = side(1, grad, stride), hi = side(-1, g, 1);
  return log_add<G>(lo, hi, grad, g, stride);
}
} // namespace detail

// Log probability of a response between two times. Response 0 includes both boundaries.
inline double log_interval(double lower, double upper, int response, double a, double v,
                           double t0, double z, double sv = 0, double sz = 0, double st0 = 0,
                           double *score = nullptr) {
  auto fn = score ? detail::interval<true> : detail::interval<false>;
  return fn(lower, upper, response, a, v, t0, z, sv, sz, st0, 26.72326583694641, {1e-3}, score,
            1);
}

// Either tail of the retained interval. Use lt == lc or uc == ut to omit a tail.
inline double log_tails(double lt, double lc, double uc, double ut, int response, double a,
                        double v, double t0, double z, double sv = 0, double sz = 0,
                        double st0 = 0, double *score = nullptr) {
  if (lc == uc) return log_interval(lt, ut, response, a, v, t0, z, sv, sz, st0, score);
  if (lt == lc) return log_interval(uc, ut, response, a, v, t0, z, sv, sz, st0, score);
  double p = log_interval(lt, lc, response, a, v, t0, z, sv, sz, st0, score);
  if (uc == ut) return p;
  double g[7];
  double q = log_interval(uc, ut, response, a, v, t0, z, sv, sz, st0, score ? g : nullptr);
  return score ? detail::log_add<true>(p, q, score, g, 1)
               : detail::log_add<false>(p, q, nullptr, nullptr, 1);
}
} // namespace rogr
