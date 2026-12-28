#include <R_ext/Rdynload.h>
#include <R_ext/Visibility.h>
#include <Rcpp.h>
#include <array>
#include <climits>
#include <type_traits>
#include <unordered_map>
#include <rogR/interval.h>
#include "simulate.h"

namespace {

// Scalar arguments have stride zero, so they need no replication.
struct Input {
  Rcpp::NumericVector data;
  const double *ptr;
  R_xlen_t stride;
  Input(SEXP x, R_xlen_t n, const char *name)
      : data(Rcpp::as<Rcpp::NumericVector>(x)), ptr(data.begin()), stride(data.size() != 1) {
    if (stride && data.size() != n)
      Rcpp::stop("%s must have length 1 or the common input length", name);
  }
  double operator[](R_xlen_t i) const { return ptr[i * stride]; }
  double get(R_xlen_t i, double fallback) const {
    double x = (*this)[i];
    return std::isnan(x) ? fallback : x;
  }
};

bool valid_parameters(double a, double v, double t0, double z, double sv, double sz, double st0) {
  if (std::isnan(a) || std::isnan(v) || std::isnan(t0) || std::isnan(z) ||
      std::isnan(sv) || std::isnan(sz) || std::isnan(st0)) return false;
  if (!(a > 0)) Rcpp::stop("a must be positive");
  if (t0 < 0 || sv < 0 || sz < 0 || st0 < 0)
    Rcpp::stop("t0, sv, sz and st0 must be non-negative");
  if (!(z > .5 * sz && z + .5 * sz < 1)) Rcpp::stop("z +/- 0.5 * sz must stay inside (0, 1)");
  if (!std::isfinite(a + std::abs(v) + t0 + sv + st0)) Rcpp::stop("parameters must be finite");
  return true;
}

Rcpp::NumericVector responses(SEXP x) {
  if (Rf_isFactor(x)) {
    Rcpp::Shield<SEXP> labels(Rf_asCharacterFactor(x));
    return responses(labels);
  }
  if (TYPEOF(x) != STRSXP) {
    if (TYPEOF(x) != REALSXP && TYPEOF(x) != LGLSXP && TYPEOF(x) != INTSXP)
      Rcpp::stop("response must be character or numeric");
    return Rcpp::as<Rcpp::NumericVector>(x);
  }
  Rcpp::NumericVector out = Rcpp::no_init(XLENGTH(x));
  Rcpp::Shield<SEXP> lower(Rf_mkChar("lower")), upper(Rf_mkChar("upper"));
  for (R_xlen_t i = 0; i < out.size(); i++) {
    SEXP v = STRING_ELT(x, i);
    if (v == lower)
      out[i] = 1;
    else if (v == upper)
      out[i] = 2;
    else if (v == NA_STRING)
      out[i] = NA_REAL;
    else
      Rcpp::stop("response must be \"upper\" or \"lower\"");
  }
  return out;
}

// One call may interleave many trials from the same condition.
using Window = std::array<double, 10>;
struct WindowHash {
  std::size_t operator()(const Window &key) const {
    std::size_t hash = 0;
    for (double x : key) hash ^= std::hash<double>{}(x) + 0x9e3779b9 + (hash << 6) + (hash >> 2);
    return hash;
  }
};
template <bool G> struct Mass {
  double logp;
  std::array<double, G ? 7 : 0> score;
};

template <bool G>
SEXP compute(SEXP rt, SEXP response, SEXP a, SEXP v, SEXP t0, SEXP z, SEXP sv, SEXP sz, SEXP st0,
             bool log_output, double abs_tol, double rel_tol, double series_tol, SEXP lt, SEXP ut,
             SEXP lc, SEXP uc, SEXP code) {
  if (!(abs_tol > 0 && std::isfinite(abs_tol)))
    Rcpp::stop("quad_tol must be positive and finite");
  if (!(rel_tol >= 0 && rel_tol < 1)) Rcpp::stop("quad_rel_tol must be in [0, 1)");
  if (!(series_tol > 0 && series_tol < 1)) Rcpp::stop("series_tol must be in (0, 1)");
  const double eps = std::clamp(6. - std::log(series_tol), 18., 40.);

  R_xlen_t n = std::max({XLENGTH(rt), XLENGTH(response), XLENGTH(a), XLENGTH(v), XLENGTH(t0),
                         XLENGTH(z), XLENGTH(sv), XLENGTH(sz), XLENGTH(st0), XLENGTH(lt),
                         XLENGTH(ut), XLENGTH(lc), XLENGTH(uc), XLENGTH(code)});
  Input time(rt, n, "rt"), choice(responses(response), n, "response"), boundary(a, n, "a"),
      drift(v, n, "v"), shift(t0, n, "t0"), start(z, n, "z"), sd(sv, n, "sv"), range(sz, n, "sz"),
      width(st0, n, "st0"), LT(lt, n, "LT"), UT(ut, n, "UT"), LC(lc, n, "LC"), UC(uc, n, "UC"),
      missing(code, n, "missingness");
  const bool shared = !(boundary.stride || drift.stride || shift.stride || start.stride ||
                        sd.stride || range.stride || width.stride);
  const bool fixed_limits = !LT.stride && !UT.stride;
  const bool ordinary = fixed_limits && !missing.stride && LT.get(0, 0) == 0 &&
                        UT.get(0, INFINITY) == INFINITY && std::isnan(missing[0]);
  std::unordered_map<Window, Mass<G>, WindowHash> masses;
  // A shared truncation window needs only one lookup for the entire call.
  const Mass<G> *normalizer = nullptr;
  Rcpp::NumericVector out = Rcpp::no_init(n);
  Rcpp::NumericMatrix scores;
  if constexpr (G) {
    if (n > INT_MAX) Rcpp::stop("Too many observations for a gradient matrix");
    scores = Rcpp::no_init_matrix(n, 7);
    Rcpp::colnames(scores) =
        Rcpp::CharacterVector::create("a", "v", "t0", "z", "sv", "sz", "st0");
  }
  double *value = out.begin(), *g = G ? scores.begin() : nullptr;

  // Compile the usual uncensored loop without window lookups.
  auto run = [&](auto mode) {
    constexpr bool plain = decltype(mode)::value;
    bool missing_par = false;
    for (R_xlen_t i = 0; i < n; i++) {
      if ((i & 8191) == 0) Rcpp::checkUserInterrupt();
      double x = time[i], r = choice[i], A = boundary[i], V = drift[i], T = shift[i],
             Z = start[i], S = sd[i], W = range[i], H = width[i];
      double status = plain ? NAN : missing[i];
      bool censored = !plain && !std::isnan(status);
      if (censored && (!(status == 1 || status == 2 || status == 3) || !std::isnan(x)))
        Rcpp::stop("censoring requires rt = NA and missingness 1, 2 or 3");

      if (!shared || i == 0) missing_par = !valid_parameters(A, V, T, Z, S, W, H);
      if (missing_par || (!censored && std::isnan(x))) {
        value[i] = NA_REAL;
        if constexpr (G)
          for (int k = 0; k < 7; k++) g[i + k * n] = NA_REAL;
        continue;
      }
      if (!censored && (!(x > 0) || !std::isfinite(x)))
        Rcpp::stop("rt must be positive and finite");
      if (r != 1 && r != 2 && !std::isnan(r))
        Rcpp::stop("numeric response must be 1 for lower or 2 for upper");
      double *grad = G ? g + i : nullptr;
      int side = std::isnan(r) ? 0 : int(r);
      if constexpr (plain) {
        value[i] = rogr::detail::density<G>(x, side, A, V, T, Z, S, W, H, log_output, eps,
                                             abs_tol, rel_tol, grad, n);
        continue;
      }

      double l = LT.get(i, 0), u = UT.get(i, INFINITY);
      if (!(0 <= l && l < u)) Rcpp::stop("require 0 <= LT < UT");
      auto mass = [&](double lo, double hi, int response) -> const Mass<G> & {
        Window key{lo, hi, double(response), A, V, T, Z, S, W, H};
        auto [it, inserted] = masses.try_emplace(key);
        auto &p = it->second;
        if (inserted)
          p.logp = rogr::detail::interval<G>(lo, hi, response, A, V, T, Z, S, W, H, eps,
                                             {std::max(abs_tol, rel_tol)}, p.score.data(), 1);
        return p;
      };
      double p;
      if (!censored) {
        if (x < l || x > u) x = 0;
        p = rogr::detail::density<G>(x, side, A, V, T, Z, S, W, H, true, eps, abs_tol, rel_tol,
                                     grad, n);
      } else {
        double lc = LC.get(i, 0), uc = UC.get(i, INFINITY);
        bool low = status != 2, high = status != 1;
        if ((low && !(l < lc && lc <= u)) || (high && !(l <= uc && uc < u)) ||
            (low && high && lc > uc))
          Rcpp::stop("require LT < LC <= UT for left censoring, LT <= UC < UT for right, and LC "
                     "<= UC for both");
        if (low && high && lc == uc) {
          lc = u;
          high = false;
        }
        const auto &first = low ? mass(l, lc, side) : mass(uc, u, side);
        p = first.logp;
        if constexpr (G)
          for (int k = 0; k < 7; k++) grad[k * n] = first.score[k];
        if (low && high) {
          const auto &right = mass(uc, u, side);
          p = rogr::detail::log_add<G>(p, right.logp, grad, right.score.data(), n);
        }
      }
      if (l > T || std::isfinite(u)) {
        if (!shared || !fixed_limits || !normalizer) normalizer = &mass(l, u, 0);
        if (normalizer->logp != -INFINITY) {
          p -= normalizer->logp;
          if constexpr (G)
            for (int k = 0; k < 7; k++) grad[k * n] -= normalizer->score[k];
        }
      }
      value[i] = log_output ? p : std::exp(p);
    }
  };
  if (ordinary)
    run(std::true_type{});
  else
    run(std::false_type{});

  if constexpr (G)
    return Rcpp::List::create(Rcpp::Named("log_likelihood") = out,
                              Rcpp::Named("gradient") = scores);
  return out;
}
} // namespace

extern "C" SEXP rogR_ddm(SEXP rt, SEXP response, SEXP a, SEXP v, SEXP t0, SEXP z, SEXP sv,
                         SEXP sz, SEXP st0, SEXP log, SEXP abs_tol, SEXP rel_tol,
                         SEXP series_tol, SEXP grad, SEXP lt, SEXP ut, SEXP lc, SEXP uc,
                         SEXP code) {
  BEGIN_RCPP
  auto run = Rcpp::as<bool>(grad) ? compute<true> : compute<false>;
  return run(rt, response, a, v, t0, z, sv, sz, st0, Rcpp::as<bool>(log),
             Rcpp::as<double>(abs_tol), Rcpp::as<double>(rel_tol), Rcpp::as<double>(series_tol),
             lt, ut, lc, uc, code);
  END_RCPP
}

extern "C" SEXP rogR_simulate(SEXP n_, SEXP a, SEXP v, SEXP t0, SEXP z, SEXP sv, SEXP sz,
                              SEXP st0) {
  BEGIN_RCPP
  double size = Rcpp::as<double>(n_);
  if (!(size >= 0 && size <= INT_MAX && size == std::floor(size)))
    Rcpp::stop("n must be a non-negative integer");
  int n = int(size);
  Input boundary(a, n, "a"), drift(v, n, "v"), shift(t0, n, "t0"), start(z, n, "z"),
      sd(sv, n, "sv"), range(sz, n, "sz"), width(st0, n, "st0");
  Rcpp::NumericVector rt = Rcpp::no_init(n);
  Rcpp::IntegerVector response = Rcpp::no_init(n);
  Rcpp::RNGScope rng;
  rogr::detail::Normals normals;
  const bool shared = !(boundary.stride || drift.stride || shift.stride || start.stride ||
                        sd.stride || range.stride || width.stride);
  const bool fixed = !boundary.stride && !drift.stride && !start.stride &&
                     !sd.stride && !range.stride && !sd[0] && !range[0];
  rogr::detail::ExitProposal proposal{};
  for (int i = 0; i < n; i++) {
    if ((i & 8191) == 0) Rcpp::checkUserInterrupt();
    double A = boundary[i], V = drift[i], T = shift[i], Z = start[i], S = sd[i],
           W = range[i], H = width[i];
    if ((!shared || i == 0) && !valid_parameters(A, V, T, Z, S, W, H))
      Rcpp::stop("missing simulation parameter");
    if (!fixed || i == 0) {
      if (S) V += S * normals.next();
      if (W) Z += W * (unif_rand() - .5);
      if (!std::isfinite(A * V)) Rcpp::stop("scaled drift is too large");
      proposal = rogr::detail::ExitProposal(Z, A * V);
    }
    if (H) T += H * unif_rand();
    rt[i] = T + A * A * proposal.sample(response[i], normals);
  }
  auto rows = Rcpp::List::create(Rcpp::Named("rt") = rt, Rcpp::Named("response") = response);
  rows.attr("class") = "data.frame";
  rows.attr("row.names") = Rcpp::IntegerVector::create(NA_INTEGER, -n);
  return rows;
  END_RCPP
}

extern "C" void attribute_visible R_init_rogR(DllInfo *dll) {
  static const R_CallMethodDef methods[] = {
      {"rogR_ddm", reinterpret_cast<DL_FUNC>(&rogR_ddm), 19},
      {"rogR_simulate", reinterpret_cast<DL_FUNC>(&rogR_simulate), 8},
      {nullptr, nullptr, 0}};
  R_registerRoutines(dll, nullptr, methods, nullptr, nullptr);
  R_useDynamicSymbols(dll, FALSE);
  R_forceSymbols(dll, TRUE);
}
