#include <Rcpp.h>
#include <R_ext/Rdynload.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <queue>
#include <string>
#include <vector>

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kLn2 = 0.693147180559945309417232121458;
constexpr double kLnPi = 1.14472988584940017414342735135;
constexpr double kLnSqrtPi = 0.572364942924700087071713675677;
constexpr double kLnSqrtTwoPi = 0.918938533204672741780329736406;
constexpr double kNegInf = -std::numeric_limits<double>::infinity();
constexpr int kMaxDirectSeriesTerms = 100000;
constexpr int kMaxSzIntegratedSmallTerms = 24;
constexpr double kDirectDensitySwitchTime = 0.2;
constexpr double kVariableDriftSzSmallSwitchTime = 0.01;
constexpr double kMinDirectSeriesErr = 1.0e-300;
constexpr std::size_t kWienRMaxEval = 6000;

struct SignedLog {
  int sign = 0;
  double log_abs = kNegInf;
};

struct DensityInterval {
  double drift = 0.0;
  double lower_w = 0.0;
  double upper_w = 0.0;
};

double log_sum(const double a, const double b) {
  if (a == kNegInf) {
    return b;
  }
  if (b == kNegInf) {
    return a;
  }
  return a > b ? a + std::log1p(std::exp(b - a))
               : b + std::log1p(std::exp(a - b));
}

double log_abs_diff(const double a, const double b) {
  if (b == kNegInf) {
    return a;
  }
  if (a == kNegInf) {
    return b;
  }
  if (a > b) {
    return a + std::log1p(-std::exp(b - a));
  }
  if (b > a) {
    return b + std::log1p(-std::exp(a - b));
  }
  return kNegInf;
}

double log_ordered_diff(const double a, const double b) {
  if (b == kNegInf) {
    return a;
  }
  if (a <= b) {
    return kNegInf;
  }
  return a + std::log1p(-std::exp(b - a));
}

SignedLog signed_log_add(const SignedLog a, const SignedLog b) {
  if (a.sign == 0 || a.log_abs == kNegInf) {
    return b;
  }
  if (b.sign == 0 || b.log_abs == kNegInf) {
    return a;
  }
  if (a.sign == b.sign) {
    return {a.sign, log_sum(a.log_abs, b.log_abs)};
  }
  if (a.log_abs > b.log_abs) {
    return {a.sign, log_ordered_diff(a.log_abs, b.log_abs)};
  }
  if (b.log_abs > a.log_abs) {
    return {b.sign, log_ordered_diff(b.log_abs, a.log_abs)};
  }
  return {};
}

void signed_log_accumulate(SignedLog &total, const int sign,
                           const double log_abs) {
  if (sign == 0 || !std::isfinite(log_abs)) {
    return;
  }
  total = signed_log_add(total, {sign, log_abs});
}

double log_normal_cdf(const double x) {
  return R::pnorm(x, 0.0, 1.0, true, true);
}

double log_normal_cdf_diff(const double upper, const double lower) {
  if (!(upper > lower)) {
    return kNegInf;
  }
  if (std::isinf(lower) && lower < 0.0) {
    return log_normal_cdf(upper);
  }
  if (std::isinf(upper) && upper > 0.0) {
    return log_normal_cdf(-lower);
  }
  if (upper <= 0.0) {
    return log_ordered_diff(log_normal_cdf(upper), log_normal_cdf(lower));
  }
  if (lower >= 0.0) {
    return log_ordered_diff(log_normal_cdf(-lower), log_normal_cdf(-upper));
  }

  const double diff = R::pnorm(upper, 0.0, 1.0, true, false) -
                      R::pnorm(lower, 0.0, 1.0, true, false);
  return diff > 0.0 ? std::log(diff) : kNegInf;
}

double short_terms(const double t, const double w, const double eps) {
  const double k1 = (std::sqrt(2.0 * t) + w) / 2.0;
  const double u_eps =
      std::min(-1.0, kLn2 + kLnPi + 2.0 * std::log(t) + 2.0 * eps);
  const double arg = -t * (u_eps - std::sqrt(-2.0 * u_eps - 2.0));
  const double k2 = arg > 0.0 ? 0.5 * (std::sqrt(arg) - w) : k1;
  return std::ceil(std::max(k1, k2));
}

double large_terms(const double q, const double w, const double err) {
  const double k1 = 1.0 / (kPi * std::sqrt(q));
  double k2 = 0.0;
  const double temp = -2.0 * (std::log(kPi * q) + err);
  if (temp >= 0.0) {
    k2 = std::sqrt(temp / (kPi * kPi * q));
  }
  return std::ceil(std::max(k1, k2));
}

double log_short_density(const double t, const double w, const int k_max) {
  if (w == 0.0) {
    return kNegInf;
  }

  double fplus = kNegInf;
  double fminus = kNegInf;
  const double two_t = 2.0 * t;

  for (int k = k_max; k >= 1; --k) {
    const double plus = w + 2.0 * static_cast<double>(k);
    const double minus = w - 2.0 * static_cast<double>(k);
    fplus =
        log_sum(std::log(plus) - plus * plus / two_t, fplus);
    fminus =
        log_sum(std::log(-minus) - minus * minus / two_t, fminus);
  }

  fplus = log_sum(std::log(w) - w * w / two_t, fplus);
  return -0.5 * kLn2 - kLnSqrtPi - 1.5 * std::log(t) +
         log_abs_diff(fplus, fminus);
}

double log_large_density(const double q, const double w, const int k_max) {
  if (w == 0.0) {
    return kNegInf;
  }

  double fplus = kNegInf;
  double fminus = kNegInf;
  const double half_q = q / 2.0;

  for (int k = k_max; k >= 1; --k) {
    const double k_double = static_cast<double>(k);
    const double temp = k_double * kPi;
    const double sine = std::sin(temp * w);
    const double term = std::log(k_double) - temp * temp * half_q;
    if (sine > 0.0) {
      fplus = log_sum(term + std::log(sine), fplus);
    } else if (sine < 0.0) {
      fminus = log_sum(term + std::log(-sine), fminus);
    }
  }

  return log_abs_diff(fplus, fminus) + kLnPi;
}

int large_terms_direct(const double t_scaled, const double err) {
  const double boundary = 1.0 / (kPi * std::sqrt(t_scaled));
  if (!(err * kPi * t_scaled < 1.0)) {
    return static_cast<int>(std::ceil(boundary));
  }

  const double terms =
      std::sqrt(-2.0 * std::log(kPi * t_scaled * err) /
                (kPi * kPi * t_scaled));
  return static_cast<int>(std::ceil(std::max(boundary, terms)));
}

bool direct_error_from_leading(const double log_precision,
                               const double leading,
                               double &sum_err) {
  const double log_sum_err = log_precision - leading;
  if (log_sum_err > 700.0) {
    sum_err = std::numeric_limits<double>::infinity();
    return true;
  }
  sum_err = std::exp(log_sum_err);
  if (sum_err < kMinDirectSeriesErr) {
    sum_err = kMinDirectSeriesErr;
  }
  return std::isfinite(sum_err) || std::isinf(sum_err);
}

bool small_sum_direct_swse(const double t, const double a, const double w,
                           const double err, double &sum) {
  const int min_terms =
      static_cast<int>(std::sqrt(t) / a - w);
  const double gamma = -a * a / (2.0 * t);
  sum = w * std::exp(gamma * w * w);

  double term = 0.0;
  double rj = 0.0;
  int j = 0;
  int used_terms = 1;

  if (min_terms % 2) {
    ++j;
    rj = static_cast<double>(j) + 1.0 - w;
    term = rj * std::exp(gamma * rj * rj);
    sum -= term;
    ++used_terms;
    while (j < min_terms) {
      ++j;
      rj = static_cast<double>(j) + w;
      sum += rj * std::exp(gamma * rj * rj);
      ++used_terms;
      ++j;
      rj = static_cast<double>(j) + 1.0 - w;
      term = rj * std::exp(gamma * rj * rj);
      sum -= term;
      ++used_terms;
      if (used_terms > kMaxDirectSeriesTerms) {
        return false;
      }
    }
    ++j;
    rj = static_cast<double>(j) + w;
    term = rj * std::exp(gamma * rj * rj);
    sum += term;
    ++used_terms;
    while (term > err) {
      ++j;
      rj = static_cast<double>(j) + 1.0 - w;
      term = rj * std::exp(gamma * rj * rj);
      sum -= term;
      ++used_terms;
      if (term <= err) {
        break;
      }
      ++j;
      rj = static_cast<double>(j) + w;
      term = rj * std::exp(gamma * rj * rj);
      sum += term;
      ++used_terms;
      if (used_terms > kMaxDirectSeriesTerms) {
        return false;
      }
    }
  } else {
    while (j < min_terms) {
      ++j;
      rj = static_cast<double>(j) + 1.0 - w;
      sum -= rj * std::exp(gamma * rj * rj);
      ++used_terms;
      ++j;
      rj = static_cast<double>(j) + w;
      term = rj * std::exp(gamma * rj * rj);
      sum += term;
      ++used_terms;
      if (used_terms > kMaxDirectSeriesTerms) {
        return false;
      }
    }
    ++j;
    rj = static_cast<double>(j) + 1.0 - w;
    term = rj * std::exp(gamma * rj * rj);
    sum -= term;
    ++used_terms;
    while (term > err) {
      ++j;
      rj = static_cast<double>(j) + w;
      term = rj * std::exp(gamma * rj * rj);
      sum += term;
      ++used_terms;
      if (term <= err) {
        break;
      }
      ++j;
      rj = static_cast<double>(j) + 1.0 - w;
      term = rj * std::exp(gamma * rj * rj);
      sum -= term;
      ++used_terms;
      if (used_terms > kMaxDirectSeriesTerms) {
        return false;
      }
    }
  }

  return std::isfinite(sum) && sum > 0.0;
}

bool large_sum_direct(const double t, const double a, const double w,
                      const int k_max, double &sum) {
  if (k_max < 1 || k_max > kMaxDirectSeriesTerms) {
    return false;
  }
  const double gamma = -kPi * kPi * t / (2.0 * a * a);
  sum = 0.0;
  for (int k = 1; k <= k_max; ++k) {
    const double k_double = static_cast<double>(k);
    sum += std::sin(k_double * w * kPi) *
           std::exp(gamma * k_double * k_double) * k_double;
  }
  return std::isfinite(sum) && sum > 0.0;
}

bool wiener_log_density_direct(double q, const double a, const double drift,
                               const double z, const double sv,
                               const double log_precision,
                               double &log_density) {
  if (q == 0.0) {
    log_density = kNegInf;
    return true;
  }

  double w = z;
  double v = drift;
  if (q >= 0.0) {
    w = 1.0 - z;
    v = -drift;
  } else {
    q = std::fabs(q);
  }

  const double t_scaled = q / (a * a);
  const double eta_sq = sv * sv;
  const double denom = 1.0 + eta_sq * q;
  const double aw = a * w;
  const double exponent =
      (eta_sq * aw * aw - 2.0 * v * aw - v * v * q) / (2.0 * denom);

  double sum = 0.0;
  double sum_err = 0.0;
  if (t_scaled > kDirectDensitySwitchTime) {
    const double leading =
        exponent - 0.5 * std::log(denom) - 2.0 * std::log(a);
    if (!direct_error_from_leading(log_precision, leading, sum_err)) {
      return false;
    }
    const int k_large = large_terms_direct(t_scaled, sum_err);
    if (!large_sum_direct(q, a, w, k_large, sum)) {
      return false;
    }
    log_density = leading + kLnPi + std::log(sum);
    return std::isfinite(log_density);
  }

  const double leading = std::log(a) - 1.5 * std::log(q) -
                         kLnSqrtTwoPi - 0.5 * std::log(denom) + exponent;
  if (!direct_error_from_leading(log_precision, leading, sum_err)) {
    return false;
  }
  if (!small_sum_direct_swse(q, a, w, sum_err, sum)) {
    return false;
  }
  log_density = leading + std::log(sum);
  return std::isfinite(log_density);
}

double wiener_log_density(double q, const double a, const double drift,
                          const double z, const double sv,
                          const double log_precision) {
  if (q == 0.0) {
    return kNegInf;
  }

  double w = z;
  double v = drift;
  if (q >= 0.0) {
    w = 1.0 - z;
    v = -drift;
  } else {
    q = std::fabs(q);
  }

  const double q_scaled = q / (a * a);
  const double eta_sq = sv * sv;
  const double temp = 1.0 + eta_sq * q;
  const double aw = a * w;
  const double leading =
      (eta_sq * aw * aw - 2.0 * a * v * w - v * v * q) /
          (2.0 * temp) -
      2.0 * std::log(a) - 0.5 * std::log(temp);
  const double eps = log_precision - leading;

  const double k_short = short_terms(q_scaled, w, eps);
  const double k_large = large_terms(q_scaled, w, eps);

  if (2.0 * k_short <= k_large) {
    return leading +
           log_short_density(q_scaled, w, static_cast<int>(k_short));
  }

  return leading +
         log_large_density(q_scaled, w, static_cast<int>(k_large));
}

double positive_density(const double q, const double a, const double v,
                        const double z, const double sv,
                        const double log_precision) {
  double log_density = kNegInf;
  if (!wiener_log_density_direct(q, a, v, z, sv, log_precision,
                                 log_density)) {
    log_density = wiener_log_density(q, a, v, z, sv, log_precision);
  }
  if (!std::isfinite(log_density)) {
    return 0.0;
  }
  return std::exp(log_density);
}

DensityInterval density_interval_for_start_point(const int response_sign,
                                                 const double drift,
                                                 const double z,
                                                 const double sz) {
  const double center_w = response_sign == 1 ? 1.0 - z : z;
  return {response_sign == 1 ? -drift : drift, center_w - 0.5 * sz,
          center_w + 0.5 * sz};
}

bool log_integral_y_exp_quadratic(const double quad, const double linear,
                                  const double constant, const double lower,
                                  const double upper,
                                  const int expected_sign,
                                  double &log_abs_integral) {
  if (!(upper > lower) || !(quad < 0.0)) {
    return false;
  }

  const double sigma_sq = -1.0 / (2.0 * quad);
  const double sigma = std::sqrt(sigma_sq);
  const double mu = -linear / (2.0 * quad);
  const double z_lower = (lower - mu) / sigma;
  const double z_upper = (upper - mu) / sigma;
  const double log_delta = log_normal_cdf_diff(z_upper, z_lower);
  if (!std::isfinite(log_delta)) {
    return false;
  }

  const double log_const = constant - linear * linear / (4.0 * quad);
  const double log_i0 = log_const + std::log(sigma) + kLnSqrtTwoPi +
                        log_delta;

  SignedLog total;
  if (mu != 0.0) {
    signed_log_accumulate(total, mu > 0.0 ? 1 : -1,
                          std::log(std::fabs(mu)) + log_i0);
  }

  const double log_lower_kernel = -0.5 * z_lower * z_lower;
  const double log_upper_kernel = -0.5 * z_upper * z_upper;
  if (log_lower_kernel != log_upper_kernel) {
    const int sign = log_lower_kernel > log_upper_kernel ? 1 : -1;
    const double log_boundary =
        std::log(sigma_sq) + log_const +
        log_abs_diff(log_lower_kernel, log_upper_kernel);
    signed_log_accumulate(total, sign, log_boundary);
  }

  if (total.sign == 0 || total.log_abs == kNegInf) {
    return false;
  }
  if (expected_sign != 0 && total.sign != expected_sign) {
    return false;
  }

  log_abs_integral = total.log_abs;
  return std::isfinite(log_abs_integral);
}

bool try_sz_integrated_small_density(const double t, const double a,
                                     const double v, const double sv,
                                     const double lower_w,
                                     const double upper_w,
                                     const int k_max,
                                     double &density) {
  if (k_max < 0 || k_max > kMaxSzIntegratedSmallTerms) {
    return false;
  }

  const double eta_sq = sv * sv;
  const double d = 1.0 + eta_sq * t;
  const double a_sq = a * a;
  const double x = t / a_sq;
  const double quad = -a_sq / (2.0 * d * t);
  const double common =
      -2.0 * std::log(a) - 0.5 * std::log(d) - v * v * t / (2.0 * d) -
      0.5 * kLn2 - kLnSqrtPi - 1.5 * std::log(x);

  SignedLog total;
  for (int j = -k_max; j <= k_max; ++j) {
    const double offset = 2.0 * static_cast<double>(j);
    const double lower_y = lower_w + offset;
    const double upper_y = upper_w + offset;
    const int sign = lower_y > 0.0 ? 1 : (upper_y < 0.0 ? -1 : 0);
    if (sign == 0) {
      return false;
    }

    const double linear = -(eta_sq * a_sq * offset + a * v) / d;
    const double constant =
        common + eta_sq * a_sq * offset * offset / (2.0 * d) +
        a * v * offset / d;
    double log_abs = kNegInf;
    if (!log_integral_y_exp_quadratic(quad, linear, constant, lower_y,
                                      upper_y, sign, log_abs)) {
      return false;
    }
    signed_log_accumulate(total, sign, log_abs);
  }

  if (total.sign <= 0 || total.log_abs == kNegInf) {
    return false;
  }

  density = std::exp(total.log_abs - std::log(upper_w - lower_w));
  return std::isfinite(density) && density >= 0.0;
}

bool try_sz_integrated_large_density_fixed_drift(
    const double t, const double a, const double v, const double lower_w,
    const double upper_w, const int k_max, double &density) {
  if (k_max < 1 || k_max > kMaxDirectSeriesTerms) {
    return false;
  }

  const double x = t / (a * a);
  const double alpha = -a * v;
  const double denom_base = alpha * alpha;
  const double common = -0.5 * v * v * t - 2.0 * std::log(a) + kLnPi;

  SignedLog total;
  for (int k = 1; k <= k_max; ++k) {
    const double k_double = static_cast<double>(k);
    const double beta = kPi * k_double;
    const double denom = denom_base + beta * beta;
    const auto primitive = [&](const double w) {
      return std::exp(alpha * w) *
             (alpha * std::sin(beta * w) - beta * std::cos(beta * w)) /
             denom;
    };
    const double integral = primitive(upper_w) - primitive(lower_w);
    if (integral == 0.0) {
      continue;
    }
    const double log_abs =
        common + std::log(k_double) - 0.5 * beta * beta * x +
        std::log(std::fabs(integral));
    signed_log_accumulate(total, integral > 0.0 ? 1 : -1, log_abs);
  }

  if (total.sign <= 0 || total.log_abs == kNegInf) {
    return false;
  }

  density = std::exp(total.log_abs - std::log(upper_w - lower_w));
  return std::isfinite(density) && density >= 0.0;
}

bool try_sz_integrated_density(const double t, const int response_sign,
                               const double a, const double drift,
                               const double z, const double sv,
                               const double sz,
                               const double log_precision,
                               double &density) {
  if (!(t > 0.0) || !(sz > 0.0)) {
    return false;
  }

  const DensityInterval interval =
      density_interval_for_start_point(response_sign, drift, z, sz);
  if (!(interval.lower_w > 0.0 && interval.upper_w < 1.0)) {
    return false;
  }

  const auto leading_at = [&](const double w_i) {
    const double eta_sq = sv * sv;
    const double d = 1.0 + eta_sq * t;
    const double aw = a * w_i;
    return (eta_sq * aw * aw - 2.0 * a * interval.drift * w_i -
            interval.drift * interval.drift * t) /
               (2.0 * d) -
           2.0 * std::log(a) - 0.5 * std::log(d);
  };

  const double x = t / (a * a);
  const double mid_w = 0.5 * (interval.lower_w + interval.upper_w);
  const double eps_lower = log_precision - leading_at(interval.lower_w);
  const double eps_mid = log_precision - leading_at(mid_w);
  const double eps_upper = log_precision - leading_at(interval.upper_w);
  const int k_short =
      std::max(0, static_cast<int>(std::max(
                      {short_terms(x, interval.lower_w, eps_lower),
                       short_terms(x, mid_w, eps_mid),
                       short_terms(x, interval.upper_w, eps_upper)})) +
                      2);
  const int k_large =
      std::max(1, static_cast<int>(std::max(
                      {large_terms(x, interval.lower_w, eps_lower),
                       large_terms(x, mid_w, eps_mid),
                       large_terms(x, interval.upper_w, eps_upper)})) +
                      2);

  const double small_switch =
      sv == 0.0 ? kDirectDensitySwitchTime : kVariableDriftSzSmallSwitchTime;
  if (x <= small_switch) {
    return try_sz_integrated_small_density(t, a, interval.drift, sv,
                                           interval.lower_w, interval.upper_w,
                                           k_short, density);
  }

  if (sv == 0.0) {
    return try_sz_integrated_large_density_fixed_drift(
        t, a, interval.drift, interval.lower_w, interval.upper_w, k_large,
        density);
  }

  return false;
}

template <typename Fn>
double safe_eval_integrand(const Fn &fn, const double x) {
  const double value = fn(x);
  return std::isfinite(value) ? value : 0.0;
}

template <typename Fn>
double safe_eval_integrand_2d(const Fn &fn, const std::array<double, 2> &x) {
  const double value = fn(x);
  return std::isfinite(value) ? value : 0.0;
}

struct CubatureRule {
  double result = 0.0;
  double error = 0.0;
  int split_dim = 0;
  std::size_t evals = 0;
};

template <typename Fn>
CubatureRule wienr_gk15_rule(const Fn &fn, const double lower,
                             const double upper) {
  static constexpr std::array<double, 7> x = {
      9.9145537112081263920685469752598e-01,
      9.4910791234275852452618968404809e-01,
      8.6486442335976907278971278864098e-01,
      7.4153118559939443986386477328110e-01,
      5.8608723546769113029414483825842e-01,
      4.0584515137739716690660641207707e-01,
      2.0778495500789846760068940377309e-01};
  static constexpr std::array<double, 8> wgk = {
      2.2935322010529224963732008059913e-02,
      6.3092092629978553290700663189093e-02,
      1.0479001032225018383987632254189e-01,
      1.4065325971552591874518959051021e-01,
      1.6900472663926790282658342659795e-01,
      1.9035057806478540991325640242055e-01,
      2.0443294007529889241416199923466e-01,
      2.0948214108472782801299917489173e-01};
  static constexpr std::array<double, 4> wg = {
      1.2948496616886969327061143267787e-01,
      2.7970539148927666790146777142290e-01,
      3.8183005050511894495036977548818e-01,
      4.1795918367346938775510204081658e-01};

  const double center = 0.5 * (lower + upper);
  const double half_width = 0.5 * (upper - lower);
  const double f0 = safe_eval_integrand(fn, center);
  double kronrod = f0 * wgk[7];
  double gauss = f0 * wg[3];
  for (std::size_t i = 0; i < x.size(); ++i) {
    const double offset = half_width * x[i];
    const double f_pair = safe_eval_integrand(fn, center + offset) +
                          safe_eval_integrand(fn, center - offset);
    kronrod += f_pair * wgk[i];
    if (i % 2 == 1) {
      gauss += f_pair * wg[i / 2];
    }
  }
  kronrod *= std::fabs(half_width);
  gauss *= std::fabs(half_width);
  return {kronrod, std::fabs(kronrod - gauss), 0, 15};
}

template <typename Fn>
CubatureRule wienr_genz_malik_2d_rule(
    const Fn &fn, const std::array<double, 2> &lower,
    const std::array<double, 2> &upper) {
  constexpr int n = 2;
  constexpr double lambda2 = 0.35856858280031809199064515390794;
  constexpr double lambda3 = 0.94868329805051379959966806332982;
  constexpr double lambda4 = 0.94868329805051379959966806332982;
  constexpr double lambda5 = 0.68824720161168529772162873429362;
  constexpr double two_to_n = 4.0;
  const std::array<double, 5> w = {
      two_to_n * ((12824.0 - 9120.0 * n + 400.0 * n * n) / 19683.0),
      two_to_n * (980.0 / 6561.0),
      two_to_n * ((1820.0 - 400.0 * n) / 19683.0),
      two_to_n * (200.0 / 19683.0),
      6859.0 / 19683.0};
  const std::array<double, 4> wd = {
      two_to_n * ((729.0 - 950.0 * n + 50.0 * n * n) / 729.0),
      two_to_n * (245.0 / 486.0),
      two_to_n * ((265.0 - 100.0 * n) / 1458.0),
      two_to_n * (25.0 / 729.0)};

  std::array<double, 2> center{};
  std::array<double, 2> delta{};
  for (int i = 0; i < 2; ++i) {
    center[i] = 0.5 * (lower[i] + upper[i]);
    delta[i] = 0.5 * std::fabs(upper[i] - lower[i]);
  }
  const double volume = delta[0] * delta[1];
  if (volume == 0.0) {
    return {};
  }

  const double f1 = safe_eval_integrand_2d(fn, center);
  double f2 = 0.0;
  double f3 = 0.0;
  std::array<double, 2> divdiff{};
  for (int dim = 0; dim < 2; ++dim) {
    std::array<double, 2> point = center;
    point[dim] = center[dim] + delta[dim] * lambda2;
    double f2_i = safe_eval_integrand_2d(fn, point);
    point[dim] = center[dim] - delta[dim] * lambda2;
    f2_i += safe_eval_integrand_2d(fn, point);

    point = center;
    point[dim] = center[dim] + delta[dim] * lambda3;
    double f3_i = safe_eval_integrand_2d(fn, point);
    point[dim] = center[dim] - delta[dim] * lambda3;
    f3_i += safe_eval_integrand_2d(fn, point);

    f2 += f2_i;
    f3 += f3_i;
    divdiff[dim] = std::fabs(f3_i + 12.0 * f1 - 7.0 * f2_i);
  }

  double f4 = 0.0;
  double f5 = 0.0;
  for (const double s0 : {-1.0, 1.0}) {
    for (const double s1 : {-1.0, 1.0}) {
      std::array<double, 2> point4 = {
          center[0] + s0 * delta[0] * lambda4,
          center[1] + s1 * delta[1] * lambda4};
      f4 += safe_eval_integrand_2d(fn, point4);
      std::array<double, 2> point5 = {
          center[0] + s0 * delta[0] * lambda5,
          center[1] + s1 * delta[1] * lambda5};
      f5 += safe_eval_integrand_2d(fn, point5);
    }
  }

  const double estimate =
      volume * (w[0] * f1 + w[1] * f2 + w[2] * f3 + w[3] * f4 +
                w[4] * f5);
  const double embedded =
      volume * (wd[0] * f1 + wd[1] * f2 + wd[2] * f3 + wd[3] * f4);
  const double error = std::fabs(estimate - embedded);
  const double deltaf = error / (100.0 * volume);
  int split_dim = 0;
  double max_divdiff = 0.0;
  for (int dim = 0; dim < 2; ++dim) {
    const double diff = divdiff[dim] - max_divdiff;
    if (diff > deltaf) {
      split_dim = dim;
      max_divdiff = divdiff[dim];
    } else if (std::fabs(diff) <= deltaf && delta[dim] > delta[split_dim]) {
      split_dim = dim;
    }
  }
  return {estimate, error, split_dim, 17};
}

struct CubatureBox1D {
  double lower = 0.0;
  double upper = 0.0;
  double result = 0.0;
  double error = 0.0;
};

struct CubatureBox2D {
  std::array<double, 2> lower{};
  std::array<double, 2> upper{};
  double result = 0.0;
  double error = 0.0;
  int split_dim = 0;
};

struct CubatureBox1DCompare {
  bool operator()(const CubatureBox1D &a, const CubatureBox1D &b) const {
    return a.error < b.error;
  }
};

struct CubatureBox2DCompare {
  bool operator()(const CubatureBox2D &a, const CubatureBox2D &b) const {
    return a.error < b.error;
  }
};

double cubature_error_target(const double abs_tol, const double rel_tol,
                             const double estimate) {
  if (rel_tol <= 0.0 || !std::isfinite(estimate)) {
    return abs_tol;
  }
  return std::max(abs_tol, rel_tol * std::fabs(estimate));
}

template <typename Fn>
double wienr_adaptive_integrate_1d(const Fn &fn, const double lower,
                                   const double upper,
                                   const double abs_tol,
                                   const double rel_tol) {
  if (!(upper > lower)) {
    return 0.0;
  }
  const CubatureRule initial = wienr_gk15_rule(fn, lower, upper);
  double total = initial.result;
  double total_error = initial.error;
  std::size_t evals = initial.evals;
  if (total_error <= cubature_error_target(abs_tol, rel_tol, total) ||
      evals >= kWienRMaxEval ||
      !std::isfinite(total)) {
    return total;
  }

  std::priority_queue<CubatureBox1D, std::vector<CubatureBox1D>,
                      CubatureBox1DCompare>
      boxes;
  boxes.push({lower, upper, initial.result, initial.error});

  while (!boxes.empty() &&
         total_error > cubature_error_target(abs_tol, rel_tol, total) &&
         evals < kWienRMaxEval && std::isfinite(total)) {
    const CubatureBox1D box = boxes.top();
    boxes.pop();
    const double mid = 0.5 * (box.lower + box.upper);
    const CubatureRule left = wienr_gk15_rule(fn, box.lower, mid);
    const CubatureRule right = wienr_gk15_rule(fn, mid, box.upper);
    total += left.result + right.result - box.result;
    total_error += left.error + right.error - box.error;
    evals += left.evals + right.evals;
    boxes.push({box.lower, mid, left.result, left.error});
    boxes.push({mid, box.upper, right.result, right.error});
  }
  return total;
}

template <typename Fn>
double wienr_adaptive_integrate_2d(
    const Fn &fn, const std::array<double, 2> &lower,
    const std::array<double, 2> &upper, const double abs_tol,
    const double rel_tol) {
  if (!(upper[0] > lower[0]) || !(upper[1] > lower[1])) {
    return 0.0;
  }
  const CubatureRule initial = wienr_genz_malik_2d_rule(fn, lower, upper);
  double total = initial.result;
  double total_error = initial.error;
  std::size_t evals = initial.evals;
  if (total_error <= cubature_error_target(abs_tol, rel_tol, total) ||
      evals >= kWienRMaxEval ||
      !std::isfinite(total)) {
    return total;
  }

  std::priority_queue<CubatureBox2D, std::vector<CubatureBox2D>,
                      CubatureBox2DCompare>
      boxes;
  boxes.push({lower, upper, initial.result, initial.error, initial.split_dim});

  while (!boxes.empty() &&
         total_error > cubature_error_target(abs_tol, rel_tol, total) &&
         evals < kWienRMaxEval && std::isfinite(total)) {
    const CubatureBox2D box = boxes.top();
    boxes.pop();
    const int split_dim = box.split_dim;
    const double mid = 0.5 * (box.lower[split_dim] + box.upper[split_dim]);
    std::array<double, 2> left_upper = box.upper;
    left_upper[split_dim] = mid;
    std::array<double, 2> right_lower = box.lower;
    right_lower[split_dim] = mid;

    const CubatureRule left =
        wienr_genz_malik_2d_rule(fn, box.lower, left_upper);
    const CubatureRule right =
        wienr_genz_malik_2d_rule(fn, right_lower, box.upper);
    total += left.result + right.result - box.result;
    total_error += left.error + right.error - box.error;
    evals += left.evals + right.evals;
    boxes.push({box.lower, left_upper, left.result, left.error,
                left.split_dim});
    boxes.push({right_lower, box.upper, right.result, right.error,
                right.split_dim});
  }
  return total;
}

double ddm_density_one(const double quad_tol, const double quad_rel_tol,
                       const double rt, const int response_sign,
                       const double a, const double v, const double t0,
                       const double z, const double sv, const double sz,
                       const double st0, const double log_precision) {
  if (rt <= t0) {
    return 0.0;
  }
  const double q_hi = rt - t0;
  const bool has_sz = sz > 0.0;
  const bool has_st0 = st0 > 0.0;
  if (!has_sz && !has_st0) {
    return positive_density(response_sign * q_hi, a, v, z, sv,
                            log_precision);
  }

  const double abs_tol = std::max(quad_tol, std::numeric_limits<double>::min());
  if (has_sz && has_st0) {
    const double upper_t0 = std::min(1.0, q_hi / st0);
    if (!(upper_t0 > 0.0)) {
      return 0.0;
    }
    const auto integrand = [&](const std::array<double, 2> &x) {
      const double z_i = z + sz * (x[0] - 0.5);
      const double decision_time = q_hi - st0 * x[1];
      return decision_time > 0.0
                 ? positive_density(response_sign * decision_time, a, v, z_i,
                                    sv, log_precision)
                 : 0.0;
    };
    const double value =
        wienr_adaptive_integrate_2d(integrand, {0.0, 0.0},
                                    {1.0, upper_t0}, abs_tol, quad_rel_tol);
    return value > 0.0 && std::isfinite(value) ? value : 0.0;
  }

  if (has_sz) {
    double integrated_density = 0.0;
    if (try_sz_integrated_density(q_hi, response_sign, a, v, z, sv, sz,
                                  log_precision, integrated_density)) {
      return integrated_density;
    }

    const auto integrand = [&](const double u_z) {
      return positive_density(response_sign * q_hi, a, v,
                              z + sz * (u_z - 0.5), sv, log_precision);
    };
    const double value =
        wienr_adaptive_integrate_1d(integrand, 0.0, 1.0, abs_tol,
                                    quad_rel_tol);
    return value > 0.0 && std::isfinite(value) ? value : 0.0;
  }

  const double upper_t0 = std::min(1.0, q_hi / st0);
  if (!(upper_t0 > 0.0)) {
    return 0.0;
  }
  const auto integrand = [&](const double u_t0) {
    const double decision_time = q_hi - st0 * u_t0;
    return decision_time > 0.0
               ? positive_density(response_sign * decision_time, a, v, z, sv,
                                  log_precision)
               : 0.0;
  };
  const double value =
      wienr_adaptive_integrate_1d(integrand, 0.0, upper_t0, abs_tol,
                                  quad_rel_tol);
  return value > 0.0 && std::isfinite(value) ? value : 0.0;
}

R_xlen_t checked_length(const SEXP value, const char *name) {
  const R_xlen_t n = XLENGTH(value);
  if (n < 0) {
    Rcpp::stop("%s has invalid length", name);
  }
  return n;
}

void check_recyclable(const R_xlen_t n, const R_xlen_t len,
                      const char *name) {
  if (len != n && len != 1) {
    Rcpp::stop("%s must have length 1 or the common input length", name);
  }
}

double value_at(const Rcpp::NumericVector &x, const R_xlen_t i) {
  return x[x.size() == 1 ? 0 : i];
}

int response_sign_value_at(const SEXP response, const R_xlen_t idx) {

  switch (TYPEOF(response)) {
  case STRSXP: {
    const SEXP value = STRING_ELT(response, idx);
    if (value == NA_STRING) {
      return 0;
    }
    const std::string text = Rcpp::as<std::string>(value);
    if (text == "upper") {
      return 1;
    }
    if (text == "lower") {
      return -1;
    }
    Rcpp::stop("response must be \"upper\" or \"lower\"");
  }
  case REALSXP: {
    const double value = REAL(response)[idx];
    if (Rcpp::NumericVector::is_na(value)) {
      return 0;
    }
    if (value == 2.0) {
      return 1;
    }
    if (value == 1.0) {
      return -1;
    }
    Rcpp::stop("numeric response must be 1 for lower or 2 for upper");
  }
  case INTSXP:
  case LGLSXP: {
    const int value = INTEGER(response)[idx];
    if (value == NA_INTEGER) {
      return 0;
    }
    if (value == 2) {
      return 1;
    }
    if (value == 1) {
      return -1;
    }
    Rcpp::stop("numeric response must be 1 for lower or 2 for upper");
  }
  default:
    Rcpp::stop("response must be character or numeric");
  }

  return 0;
}

Rcpp::IntegerVector response_signs_for(const SEXP response,
                                       const R_xlen_t n) {
  Rcpp::IntegerVector signs(n);
  const R_xlen_t n_response = XLENGTH(response);
  for (R_xlen_t i = 0; i < n; ++i) {
    const R_xlen_t idx = n_response == 1 ? 0 : i;
    signs[i] = response_sign_value_at(response, idx);
  }
  return signs;
}

void validate_quad_control(const double quad_tol, const double quad_rel_tol) {
  if (!std::isfinite(quad_tol) || quad_tol <= 0.0) {
    Rcpp::stop("quad_tol must be positive and finite");
  }
  if (!std::isfinite(quad_rel_tol) || quad_rel_tol < 0.0 ||
      quad_rel_tol >= 1.0) {
    Rcpp::stop("quad_rel_tol must be finite and in [0, 1)");
  }
}

void validate_series_tol(const double series_tol) {
  if (!std::isfinite(series_tol) || series_tol <= 0.0 || series_tol >= 1.0) {
    Rcpp::stop("series_tol must be finite and in (0, 1)");
  }
}

bool any_missing(const double rt, const double a, const double v,
                 const double t0, const double z, const double sv,
                 const double sz, const double st0) {
  return Rcpp::NumericVector::is_na(rt) || Rcpp::NumericVector::is_na(a) ||
         Rcpp::NumericVector::is_na(v) || Rcpp::NumericVector::is_na(t0) ||
         Rcpp::NumericVector::is_na(z) || Rcpp::NumericVector::is_na(sv) ||
         Rcpp::NumericVector::is_na(sz) || Rcpp::NumericVector::is_na(st0);
}

void validate_one(const double rt, const double a, const double v,
                  const double t0, const double z, const double sv,
                  const double sz, const double st0) {
  if (!std::isfinite(rt) || !std::isfinite(a) || !std::isfinite(v) ||
      !std::isfinite(t0) || !std::isfinite(z) || !std::isfinite(sv) ||
      !std::isfinite(sz) || !std::isfinite(st0)) {
    Rcpp::stop("all numeric inputs must be finite");
  }
  if (rt <= 0.0) {
    Rcpp::stop("rt must be strictly positive");
  }
  if (a <= 0.0) {
    Rcpp::stop("a must be strictly positive");
  }
  if (t0 < 0.0 || sv < 0.0 || sz < 0.0 || st0 < 0.0) {
    Rcpp::stop("t0, sv, sz, and st0 must be non-negative");
  }
  if (z <= 0.0 || z >= 1.0) {
    Rcpp::stop("z must be in (0, 1)");
  }
  if (z - 0.5 * sz <= 0.0 || z + 0.5 * sz >= 1.0) {
    Rcpp::stop("z +/- 0.5 * sz must stay inside (0, 1)");
  }
}

SEXP ddm_likelihood_impl(SEXP rt_sexp, SEXP response_sexp, SEXP a_sexp,
                         SEXP v_sexp, SEXP t0_sexp, SEXP z_sexp,
                         SEXP sv_sexp, SEXP sz_sexp, SEXP st0_sexp,
                         SEXP log_sexp, SEXP quad_tol_sexp,
                         SEXP quad_rel_tol_sexp,
                         SEXP series_tol_sexp) {
  const Rcpp::NumericVector rt = Rcpp::as<Rcpp::NumericVector>(rt_sexp);
  const Rcpp::NumericVector a = Rcpp::as<Rcpp::NumericVector>(a_sexp);
  const Rcpp::NumericVector v = Rcpp::as<Rcpp::NumericVector>(v_sexp);
  const Rcpp::NumericVector t0 = Rcpp::as<Rcpp::NumericVector>(t0_sexp);
  const Rcpp::NumericVector z = Rcpp::as<Rcpp::NumericVector>(z_sexp);
  const Rcpp::NumericVector sv = Rcpp::as<Rcpp::NumericVector>(sv_sexp);
  const Rcpp::NumericVector sz = Rcpp::as<Rcpp::NumericVector>(sz_sexp);
  const Rcpp::NumericVector st0 = Rcpp::as<Rcpp::NumericVector>(st0_sexp);
  const bool log_output = Rcpp::as<bool>(log_sexp);
  const double quad_tol = Rcpp::as<double>(quad_tol_sexp);
  const double quad_rel_tol = Rcpp::as<double>(quad_rel_tol_sexp);
  const double series_tol = Rcpp::as<double>(series_tol_sexp);
  validate_quad_control(quad_tol, quad_rel_tol);
  validate_series_tol(series_tol);
  const double log_precision = std::log(series_tol);

  const R_xlen_t lengths[] = {
      checked_length(rt, "rt"),       checked_length(response_sexp, "response"),
      checked_length(a, "a"),         checked_length(v, "v"),
      checked_length(t0, "t0"),       checked_length(z, "z"),
      checked_length(sv, "sv"),       checked_length(sz, "sz"),
      checked_length(st0, "st0")};

  R_xlen_t n = 0;
  for (const R_xlen_t len : lengths) {
    n = std::max(n, len);
  }
  if (n == 0) {
    return Rcpp::NumericVector(0);
  }

  check_recyclable(n, rt.size(), "rt");
  check_recyclable(n, XLENGTH(response_sexp), "response");
  check_recyclable(n, a.size(), "a");
  check_recyclable(n, v.size(), "v");
  check_recyclable(n, t0.size(), "t0");
  check_recyclable(n, z.size(), "z");
  check_recyclable(n, sv.size(), "sv");
  check_recyclable(n, sz.size(), "sz");
  check_recyclable(n, st0.size(), "st0");

  const Rcpp::IntegerVector response_signs =
      response_signs_for(response_sexp, n);
  Rcpp::NumericVector out(n);

  for (R_xlen_t i = 0; i < n; ++i) {
    if (i % 4096 == 0) {
      Rcpp::checkUserInterrupt();
    }

    const double rt_i = value_at(rt, i);
    const double a_i = value_at(a, i);
    const double v_i = value_at(v, i);
    const double t0_i = value_at(t0, i);
    const double z_i = value_at(z, i);
    const double sv_i = value_at(sv, i);
    const double sz_i = value_at(sz, i);
    const double st0_i = value_at(st0, i);
    const int response_sign = response_signs[i];

    if (response_sign == 0 ||
        any_missing(rt_i, a_i, v_i, t0_i, z_i, sv_i, sz_i, st0_i)) {
      out[i] = NA_REAL;
      continue;
    }

    validate_one(rt_i, a_i, v_i, t0_i, z_i, sv_i, sz_i, st0_i);

    if (sz_i == 0.0 && st0_i == 0.0 && log_output) {
      const double decision_time = rt_i - t0_i;
      if (decision_time <= 0.0) {
        out[i] = kNegInf;
        continue;
      }
      double log_density = kNegInf;
      if (!wiener_log_density_direct(response_sign * decision_time, a_i, v_i,
                                     z_i, sv_i, log_precision,
                                     log_density)) {
        log_density = wiener_log_density(response_sign * decision_time, a_i,
                                         v_i, z_i, sv_i, log_precision);
      }
      out[i] = log_density;
      continue;
    }

    const double density =
        ddm_density_one(quad_tol, quad_rel_tol, rt_i, response_sign, a_i, v_i,
                        t0_i, z_i, sv_i, sz_i, st0_i, log_precision);
    out[i] = log_output ? (density > 0.0 ? std::log(density) : kNegInf)
                        : density;
  }

  return out;
}

} // namespace

extern "C" SEXP _driftR_ddm_likelihood_cpp(SEXP rt_sexp, SEXP response_sexp,
                                           SEXP a_sexp, SEXP v_sexp,
                                           SEXP t0_sexp, SEXP z_sexp,
                                           SEXP sv_sexp, SEXP sz_sexp,
                                           SEXP st0_sexp, SEXP log_sexp,
                                           SEXP quad_tol_sexp,
                                           SEXP quad_rel_tol_sexp,
                                           SEXP series_tol_sexp) {
  BEGIN_RCPP
  return ddm_likelihood_impl(rt_sexp, response_sexp, a_sexp, v_sexp, t0_sexp,
                             z_sexp, sv_sexp, sz_sexp, st0_sexp, log_sexp,
                             quad_tol_sexp, quad_rel_tol_sexp, series_tol_sexp);
  END_RCPP
}

static const R_CallMethodDef CallEntries[] = {
    {"_driftR_ddm_likelihood_cpp",
     reinterpret_cast<DL_FUNC>(&_driftR_ddm_likelihood_cpp), 13},
    {NULL, NULL, 0}};

extern "C" void R_init_driftR(DllInfo *dll) {
  R_registerRoutines(dll, NULL, CallEntries, NULL, NULL);
  R_useDynamicSymbols(dll, FALSE);
}
