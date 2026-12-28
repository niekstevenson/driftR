#pragma once
#include <algorithm>
#include <cmath>

namespace rogr::detail {
// Polynomial for (3+x) erfcx(x) on the mapped positive half-line.
// Chebyshev interpolation at the 24 roots of T24 in y=(x-3)/(x+3).
inline double scaled_erfc(double x) {
  double inv = 1 / (x + 3), y = (x - 3) * inv, u = y * y;
  double a = 8.4478527843229504e-10, b = 1.1159123899250384e-11;
  a = a * u - 8.8878448915169469e-09;
  b = b * u - 3.5913611171610954e-09;
  a = a * u + 5.166814761898454e-08;
  b = b * u + 5.0013201842912371e-08;
  a = a * u - 2.3454670002624263e-07;
  b = b * u - 4.1175975918937592e-07;
  a = a * u + 9.994379361081014e-07;
  b = b * u + 2.7678112255272805e-06;
  a = a * u - 4.7493910321321408e-06;
  b = b * u - 1.7471605752302332e-05;
  a = a * u + 3.0398190522120801e-05;
  b = b * u + 0.00010756178250002073;
  a = a * u - 0.00027677784820096592;
  b = b * u - 0.00054830974524775335;
  a = a * u + 0.0030340620011959822;
  b = b * u - 0.0012124166215147798;
  a = a * u - 0.026827234624480615;
  b = b * u + 0.11952776128697859;
  a = a * u - 0.31046726190056667;
  b = b * u + 0.59022835710410848;
  a = a * u - 0.88339445316988363;
  b = b * u + 1.0740069070883396;
  return (a * y + b) * inv;
}

constexpr double pi = 3.14159265358979323846;
constexpr double hpi = 0.5 * pi * pi;
constexpr double inv_sqrt_2pi = 0.39894228040143267794;
constexpr double inv_sqrt_2 = 0.7071067811865475244;

// Density and unnormalised partial derivatives. The time derivative t
// is with respect to a shift of the origin, i.e. minus d/dt.
// w is the centre of the starting interval, z and h the two full widths.
template <bool G> struct Score {
  double f = 0, b = 0, s = 0, w = 0, t = 0, z = 0, h = 0;
  void add(const Score &a, double weight) {
    f += a.f * weight;
    if constexpr (G) {
      b += a.b * weight;
      s += a.s * weight;
      w += a.w * weight;
      t += a.t * weight;
      z += a.z * weight;
      h += a.h * weight;
    }
  }
  void scale(double x) {
    f *= x;
    if constexpr (G) {
      b *= x;
      s *= x;
      w *= x;
      t *= x;
      z *= x;
      h *= x;
    }
  }
};

// Unit boundary. b = signed drift * a, s = drift SD * a.
// Dividing all terms by exp(shift) preserves scores even in the tails.
struct Model {
  double b, s, eps, shift = 0;
};

// The long-time series decays as exp(-k^2 pi^2 t/2). For t >= .16,
// the first omitted exponential is < 4e-17 relative to the leading one.
// Evaluate sin(k x) / sin(x) by recurrence and share the weights over starts.
struct Harmonics {
  double c2, c3, c4, c5, c6;
  explicit Harmonics(double t) {
    double e = std::exp(-hpi * t), e2 = e * e, e3 = e2 * e, e8 = e3 * e3 * e2;
    c2 = 2 * e3;
    c3 = 3 * e8;
    c4 = 4 * e8 * e3 * e3 * e;
    c5 = 5 * e8 * e8 * e8;
    c6 = 6 * e8 * e8 * e8 * e8 * e3;
  }
  template <bool G, bool factor = false> Score<G> at(Model &m, double t, double w) const {
    double s2 = m.s * m.s, D = 1 + s2 * t, r = 1 / D, q = (w + m.b * t) * r,
           h = (s2 * w - m.b) * r;
    double x = std::min(w, 1 - w) * pi;
    double sn = std::sin(x), c = std::cos(x) * (w > .5 ? -1 : 1);
    double a = 2 * c, b = a * a - 1, d = a * (b - 1), e = a * d - b;
    double f2 = a * c2, f3 = b * c3, f4 = d * c4, f5 = e * c5, f6 = (a * e - d) * c6;
    double f = 1 + f2 + f3 + f4 + f5 + f6;
    double exponent = .5 * (s2 * w * w - 2 * m.b * w - m.b * m.b * t) * r - hpi * t;
    double C = pi * std::sqrt(r);
    if constexpr (factor)
      m.shift = exponent;
    else
      C *= std::exp(exponent - m.shift);
    Score<G> y{C * sn * f};
    if constexpr (G) {
      double dc = a * c - 1, dd = a * dc - c, de = a * dd - dc, df = a * de - dd;
      y.w = h * y.f + C * pi *
                          (c + 2 * c2 * dc + 3 * c3 * dd + 4 * c4 * de + 5 * c5 * df +
                           6 * c6 * (a * df - de));
      y.t = .5 * (h * h + s2 * r) * y.f +
            C * sn * hpi * (1 + 4 * f2 + 9 * f3 + 16 * f4 + 25 * f5 + 36 * f6);
      y.b = -q * y.f;
      y.s = m.s * (q * q - t * r) * y.f;
    }
    return y;
  }
};

// Short-time images at w + 2k. Keep the k=0 exponent separate so the
// leading density can be returned on the log scale, even near support.
template <bool G, bool factor = false> inline Score<G> point(Model &m, double t, double w) {
  Score<G> y;
  if (t >= .16) return Harmonics(t).at<G, factor>(m, t, w);
  double s2 = m.s * m.s, D = 1 + s2 * t, R = 1 / D, v = (w + m.b * t) * R;
  double h = (s2 * w - m.b) * R;

  double u = 1 / t;
  double e = -.5 * (w + m.b * t) * u * v;
  double f = w, dw = 1 - w * w * u, dt = w * w * w;
  auto add = [&](double k, double delta) {
    double r = w + k, a = std::exp(-delta * u), value = r * a;
    f += value;
    if constexpr (G) {
      dw += a * (1 - r * r * u);
      dt += value * r * r;
    }
  };
  // Near a boundary, keep cancelling images in pairs. Truncating
  // between them can leave a residual larger than the density itself.
  double cut = m.eps * t;
  if (2 * (1 - w) < cut) add(-2, 2 * (1 - w));
  if (2 * (1 + w) < cut || (w < .001 && 2 * (1 - w) < cut)) add(2, 2 * (1 + w));
  if (4 * (2 - w) < cut || (w > .999 && 2 * (1 + w) < cut)) add(-4, 4 * (2 - w));
  if (4 * (2 + w) < cut) add(4, 4 * (2 + w));
  double C = inv_sqrt_2pi * u * std::sqrt(u * R);
  if constexpr (factor)
    m.shift = e;
  else
    C *= std::exp(e - m.shift);
  y.f = C * f;
  if constexpr (G) {
    y.w = C * (dw + h * f);
    y.t = .5 * C * (f * (3 * u + h * h + s2 * R) - dt * u * u);
    y.b = -v * y.f;
    y.s = m.s * (v * v - t * R) * y.f;
  }
  return y;
}

// exp(c) Phi(-x), with e = exp(c - x*x/2) already available.
inline double mills(double x, double e, double c) {
  return x >= 0 ? .5 * e * scaled_erfc(inv_sqrt_2 * x)
                : std::exp(c) - .5 * e * scaled_erfc(-inv_sqrt_2 * x);
}

// Integrated first passage time. Each image has two tilted normal tails.
// K and C denote the tails with tilt k and -2w-k, respectively.
template <bool G> inline Score<G> cdf(Model m, double t, double w) {
  Score<G> u;

  double s2 = m.s * m.s, D = 1 + s2 * t, rho = 1 / std::sqrt(D * t), b = m.b;
  double H = (b - s2 * w) * t, r0 = (w + b * t) * rho, lead = -.5 * r0 * r0 - m.shift;
  auto add = [&](double k, double sign, double delta) {
    double r = sign * (w + k), c = -k - 2 * w;
    double e = std::exp(lead - delta / t);
    double A = mills((r * D + H) * rho, e, (r - w) * (b + .5 * s2 * (r - w)) - m.shift);
    double B = mills((r * D - H) * rho, e, (-r - w) * (b + .5 * s2 * (-r - w)) - m.shift);
    u.f += sign * (A + B);
    if constexpr (G) {
      double g = inv_sqrt_2pi * e;
      double K = sign > 0 ? A : B, C = sign > 0 ? B : A;
      u.b += sign * (k * K + c * C);
      u.s += sign * m.s * (k * k * K + c * c * C - 2 * r * t * rho * g);
      u.w -= 2 * (sign * (b + s2 * c) * C + D * rho * g);
      u.t -= sign * r * rho * g / t;
    }
  };
  add(0, 1, 0);
  for (int j = 1;; j++) {
    double x = 2 * j * (j - w);
    if (x >= m.eps * t && w <= .999) break;
    add(-2 * j, -1, x);
    double y = 2 * j * (j + w);
    if (y >= m.eps * t && w >= .001) break;
    add(2 * j, 1, y);
  }
  return u;
}

// Complete the square in each image. The density uses the first moment
// of the truncated Gaussian, its derivatives also need moments two and three.
template <bool G> Score<G> gaussian_moments(Model m, double t, double w, double z) {
  Score<G> y;

  const double s2 = m.s * m.s, D = 1 + s2 * t, sig2 = t * D, sig = std::sqrt(sig2),
               invsig = 1 / sig;
  const double L = w - .5 * z, R = w + .5 * z;
  const double xL = (L + m.b * t) * invsig, xR = (R + m.b * t) * invsig;
  double eL = -.5 * xL * xL - m.shift, eR = -.5 * xR * xR - m.shift;
  const double factor = 1 / (t * z);
  auto add = [&](double k) {
    const double a = L + k, c = R + k, v = m.b + s2 * k;
    const double A = xL + D * k * invsig, B = xR + D * k * invsig, mu = -t * v;
    const double el = std::exp(eL - k * (L + .5 * k) / t),
                 er = std::exp(eR - k * (R + .5 * k) / t);
    double prob =
        A >= 0   ? .5 * (el * scaled_erfc(inv_sqrt_2 * A) - er * scaled_erfc(inv_sqrt_2 * B))
        : B <= 0 ? .5 * (er * scaled_erfc(-inv_sqrt_2 * B) - el * scaled_erfc(-inv_sqrt_2 * A))
                 : .5 * std::exp(k * (m.b + .5 * s2 * k) - m.shift) *
                       (std::erf(inv_sqrt_2 * B) - std::erf(inv_sqrt_2 * A));
    double f = mu * prob + sig * inv_sqrt_2pi * (el - er);
    y.f += f;
    if constexpr (G) {
      double da = a * el, dc = c * er;
      double f2 = mu * f + sig2 * prob + sig * inv_sqrt_2pi * (da - dc);
      double f3 = mu * f2 + 2 * sig2 * f + sig * inv_sqrt_2pi * (a * da - c * dc);
      double h = m.b * t - k;
      y.w += dc - da;
      y.z += dc + da;
      y.b -= (f2 + h * f) / D;
      y.s += m.s * ((f3 + 2 * h * f2 + h * h * f) / D - t * f) / D;
      y.t += .5 * ((3 / t + s2 / D) * f - f3 / (t * t) +
                   (v * v * f - 2 * v * s2 * f2 + s2 * s2 * f3) / (D * D));
    }
  };
  add(0);
  for (int i = 1;; i++) {
    if (2 * i * (i - R) > m.eps * t) break;
    add(-2 * i);
    if (2 * i * (i + L) > m.eps * t) break;
    add(2 * i);
  }
  if constexpr (G) {
    y.w *= inv_sqrt_2pi * invsig;
    y.z = .5 * inv_sqrt_2pi * invsig * y.z - y.f / z;
  }
  y.scale(factor);
  return y;
}

// With constant drift both uniform integrals are elementary. Integrate
// the two tails of each image over the starting interval by parts.
template <bool G> Score<G> fixed_cdf(Model m, double t, double w, double z) {
  Score<G> y;

  double b = m.b, L = w - z / 2, R = w + z / 2, rt = std::sqrt(t), r = 1 / rt;
  double gl = -.5 * (L + b * t) * (L + b * t) / t, gr = -.5 * (R + b * t) * (R + b * t) / t;
  auto add = [&](double k, double sign) {
    double xl = L + k, xr = R + k;
    double u = std::exp(gl - k * (L + .5 * k) / t), v = std::exp(gr - k * (R + .5 * k) / t);
    double kl = mills(sign * (xl + b * t) * r, u, k * b),
           kr = mills(sign * (xr + b * t) * r, v, k * b);
    double cl = mills(sign * (xl - b * t) * r, u, (-2 * L - k) * b),
           cr = mills(sign * (xr - b * t) * r, v, (-2 * R - k) * b);
    double J = sign * (kl - kr), d = inv_sqrt_2pi * (u - v);
    double K = (xr + b * t) * kr - (xl + b * t) * kl + sign * rt * d;
    double C = b == 0 ? K : (cl - cr - sign * J) / (2 * b);
    y.f += sign * (K + C);
    if constexpr (G) {
      double M = -(k + b * t) * J + rt * d;
      // The antiderivative for nonzero b divides by b. Use its limit at zero.
      double wc = b == 0 ? .5 * ((xr * xr - t) * kr - (xl * xl - t) * kl +
                                 sign * rt * inv_sqrt_2pi * (xl * u - xr * v)) -
                               k * K
                         : (L * cl - R * cr + C - sign * M) / (2 * b);
      y.w += sign * (kr + cr - kl - cl);
      y.z += .5 * sign * (kr + cr + kl + cl);
      y.t += b * J - r * d;
      y.b += sign * (k * (K - C) - 2 * wc);
    }
  };
  add(0, 1);
  for (int j = 1; 2 * j * (j - R) < m.eps * t; ++j) {
    add(-2 * j, -1);
    if (2 * j * (j + L) >= m.eps * t) break;
    add(2 * j, 1);
  }
  y.scale(1 / z);
  if constexpr (G) y.z -= y.f / z;
  return y;
}

// In the long-time sine series the two uniform averages separate.
// For frequency p = k*pi the time average contributes
// exp(-rate*l) (1 - exp(-rate*h))/(rate*h). The k=1 exponential
// is already in m.shift. Subsequent ratios are r1^3, r1^5, ...
template <bool G, bool interval = false>
Score<G> fixed_long(Model m, double t, double w, double z, double h,
                    double span = 0, double *scale = nullptr) {
  Score<G> y;
  double b = m.b, l = t - h, a = w - .5 * z, r = w + .5 * z;
  double E = std::exp(-b * a), F = z == 0 ? E : std::exp(-b * r);
  double r1 = std::exp(-hpi * l), d3 = r1 * r1 * r1, d2 = r1 * r1, weight = 1;
  double sn = std::sin(pi * a), cs = std::cos(pi * a), su = std::sin(pi * r),
         cu = std::cos(pi * r);
  double ca = 1, cb = 1, sa = 0, sb = 0;
  for (int k = 1; (k * k - 1) * hpi * l < m.eps; k++) {
    double p = k * pi, rate = (p * p + b * b) * .5;
    double c = ca * cs - sa * sn, s = sa * cs + ca * sn;
    ca = c;
    sa = s;
    double A = E * s;
    double S = A, ds = p * E * c - b * A, dz = 0, db = -a * A;
    if (z > 0) {
      double d = cb * cu - sb * su, u = sb * cu + cb * su;
      cb = d;
      sb = u;
      double B = F * u;
      double left = b * A + p * E * c, right = b * B + p * F * d;
      S = (left - right) / (2 * rate * z);
      if constexpr (G) {
        ds = (B - A) / z;
        dz = (.5 * (B + A) - S) / z;
        db = ((A - B - a * left + r * right) / (2 * z) - b * S) / rate;
      }
    }
    double hgrad = .5 * rate, C = p * weight;
    weight *= d3;
    d3 *= d2;
    if (h > 0) {
      double H = rate * h, x = -std::expm1(-H);
      C *= x / H;
      if constexpr (G) hgrad = H < .0001 ? rate * (.5 + H / 12) : rate / x - 1 / h;
    }
    // Integrating one harmonic over a finite window adds a second
    // exponential factor. For the whole right tail it is just 1/rate.
    double moment = 0;
    if constexpr (interval) {
      C /= rate;
      moment = 1 / rate;
      if (std::isfinite(span)) {
        double D = rate * span, x = -std::expm1(-D);
        C *= x;
        if constexpr (G) {
          double edge = D < .0001 ? 1 - D * (.5 - D / 12) : D * (1 / x - 1);
          *scale -= C * S * edge;
          moment *= 1 - edge;
        }
      }
    }
    y.f += C * S;
    if constexpr (G) {
      y.w += C * ds;
      y.z += C * dz;
      y.t += C * S * rate;
      y.h += C * S * hgrad;
      y.b += C * (db - b * S * (t + moment - h * hgrad / rate));
    }
  }
  return y;
}

} // namespace rogr::detail
