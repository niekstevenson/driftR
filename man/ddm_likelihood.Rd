\name{ddm_likelihood}
\alias{ddm_likelihood}
\title{DDM Density}
\usage{
ddm_likelihood(rt, response, a, v, t0, z, sv = 0, sz = 0, st0 = 0,
  log = FALSE, quad_tol = 1e-12, quad_rel_tol = 1e-3,
  series_tol = 1e-9)
}
\arguments{
\item{rt}{Response time vector.}
\item{response}{Response boundary: \code{"upper"} or \code{"lower"}, or numeric \code{2} for upper and \code{1} for lower.}
\item{a}{Boundary separation.}
\item{v}{Drift rate.}
\item{t0}{Non-decision time.}
\item{z}{Relative starting point in \code{(0, 1)}.}
\item{sv}{Inter-trial drift-rate standard deviation.}
\item{sz}{Range of uniform starting-point variability around \code{z}.}
\item{st0}{Range of uniform non-decision-time variability from \code{t0}.}
\item{log}{Return log densities.}
\item{quad_tol}{Absolute tolerance floor for adaptive quadrature.}
\item{quad_rel_tol}{Relative tolerance for adaptive quadrature. The error target is \code{max(quad_tol, quad_rel_tol * abs(estimate))}. Set to \code{0} for absolute-error-only behavior.}
\item{series_tol}{Tolerance used to choose truncation counts for the Wiener density series.}
}
\value{Numeric vector of densities or log densities.}
\description{
Evaluates the diffusion decision model density. The five-parameter density
uses a direct variable-drift density series. If start-point variability
\code{sz} is present without non-decision-time variability, analytic
start-point integration is used where the density series admits a stable
closed-form integral. Remaining variability dimensions are integrated directly
over the density using adaptive Gauss-Kronrod quadrature in one dimension and
adaptive Genz-Malik cubature in two dimensions.
}
