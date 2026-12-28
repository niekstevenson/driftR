#pragma once
#include <R_ext/Random.h>
#include "wiener.h"
#include <stdexcept>

namespace rogr::detail {

// Conditional on a one-sided hit at time t, drift cancels in the ratio
// of two-sided to one-sided densities. Distances are in unit boundaries.
inline bool first_hit(double d, double t) {
  const double u = unif_rand();
  if (t >= 1) {
    // At long times the image terms cancel. Use the sine series instead.
    // sin(pi*d) <= pi*d. At t = 1 the ratio is below 0.30,
    // and its envelope decays faster than t^(-3) thereafter.
    if (u * t * t * t > .30) return false;
    Model zero{0, 0, 0};
    const double two = Harmonics(t).at<false>(zero, t, d).f;
    return two > 0 && u * d * inv_sqrt_2pi <
           two * t * std::sqrt(t) * std::exp(.5 * d * d / t);
  }
  // Beyond the first image, x exp(-x^2 / (2t)) decreases for x >= 1.
  // Stop as soon as the alternating lower and upper bounds decide.
  double gap = d * (1 - u);
  for (int k = 1;; ++k) {
    gap -= (2 * k - d) * std::exp(-2 * k * (k - d) / t);
    if (gap >= 0) return true;
    gap += (2 * k + d) * std::exp(-2 * k * (k + d) / t);
    if (gap <= 0) return false;
  }
}

// Reuse both independent normals from each polar draw within this call.
struct Normals {
  double spare = 0;
  bool ready = false;
  double next() {
    if (ready) {
      ready = false;
      return spare;
    }
    double x, y, r;
    do {
      x = 2 * unif_rand() - 1;
      y = 2 * unif_rand() - 1;
      r = x * x + y * y;
    } while (r >= 1 || r == 0);
    double f = std::sqrt(-2 * std::log(r) / r);
    spare = y * f;
    ready = true;
    return x * f;
  }
};

// One-sided hitting time given a hit. Sample the reciprocal to avoid
// cancellation in the inverse Gaussian root, also covering zero drift.
inline double hit_time(double d, double drift, double y) {
  double b = d * drift;
  double r = b + .5 * y + std::sqrt(y * (b + .25 * y));
  if (b == 0 || unif_rand() * (r + b) < r) return d * d / r;
  return r / (drift * drift);
}

struct ExitProposal {
  double z, drift, p_upper;

  ExitProposal() = default;
  ExitProposal(double start, double b) : z(start), drift(std::abs(b)) {
    // Each side is proposed in proportion to its one-sided hitting probability.
    double away = std::exp(-2 * drift * (b < 0 ? 1 - z : z));
    p_upper = (b < 0 ? away : 1.) / (1 + away);
  }

  double sample(int &response, Normals &normals) const {
    for (;;) {
      bool upper = unif_rand() < p_upper;
      double d = upper ? 1 - z : z;
      double z0 = normals.next();
      double t = hit_time(d, drift, z0 * z0);
      if (first_hit(d, t)) {
        response = upper ? 2 : 1;
        return t;
      }
    }
  }
};
} // namespace rogr::detail

namespace rogr {
// Keep one simulator per R RNG scope. The proposal can be reused across trials
// with the same boundary, drift and starting point and no variability in v or z.
class Simulator {
  detail::Normals normals;
  detail::ExitProposal proposal{};
  double scale = 0;

public:
  void prepare(double a, double v, double z, double sv = 0, double sz = 0) {
    if (sv) v += sv * normals.next();
    if (sz) z += sz * (unif_rand() - .5);
    if (!std::isfinite(a * v)) throw std::overflow_error("scaled drift is too large");
    proposal = detail::ExitProposal(z, a * v);
    scale = a * a;
  }

  double draw(int &response, double t0, double st0 = 0) {
    if (st0) t0 += st0 * unif_rand();
    return t0 + scale * proposal.sample(response, normals);
  }
};
} // namespace rogr
