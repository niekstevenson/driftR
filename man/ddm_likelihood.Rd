\name{ddm_likelihood}
\alias{ddm_likelihood}
\alias{ddm_gradient}
\title{Drift diffusion likelihood and gradient}
\description{
Compute the joint likelihood of each response time and choice, or its
logarithm and derivatives. The diffusion standard deviation is fixed at one.
}
\usage{
ddm_likelihood(rt, response, a, v, t0, z, sv = 0, sz = 0, st0 = 0,
  log = FALSE, quad_tol = 1e-12, quad_rel_tol = 1e-3,
  series_tol = 1e-9, LT = 0, UT = Inf, LC = 0, UC = Inf,
  missingness = NA_integer_)

ddm_gradient(rt, response, a, v, t0, z, sv = 0, sz = 0, st0 = 0,
  quad_tol = 1e-12, quad_rel_tol = 1e-3, series_tol = 1e-9,
  LT = 0, UT = Inf, LC = 0, UC = Inf, missingness = NA_integer_)
}
\arguments{
\item{rt}{Positive response time in seconds or \code{NA} for a censored time.}
\item{response}{\code{"lower"} or \code{1} for the lower boundary,
\code{"upper"} or \code{2} for the upper boundary. Factors use the labels
\code{"lower"} and \code{"upper"}. Use \code{NA}
to sum over both choices.}
\item{a}{Positive boundary separation.}
\item{v}{Mean drift rate. Positive drift favours the upper boundary.}
\item{t0}{Minimum non-decision time, in the same units as \code{rt}.}
\item{z}{Mean starting point as a proportion of \code{a} measured from
the lower boundary.}
\item{sv}{Standard deviation of normally distributed drift rates.}
\item{sz}{Full width of the uniform distribution of relative starting points.
Both \code{z - sz/2} and \code{z + sz/2} must lie strictly between 0 and 1.}
\item{st0}{Full width of the uniform distribution of non-decision times,
from \code{t0} to \code{t0 + st0}.}
\item{log}{Return log likelihoods.}
\item{quad_tol}{Positive absolute error target for numerical integration.}
\item{quad_rel_tol}{Relative integration tolerance. Use \code{1e-6} for
more precision or \code{0} to use the absolute tolerance alone.}
\item{series_tol}{Tolerance for truncating the first-passage series.}
\item{LT, UT}{Lower and upper truncation limits. Trials outside this time
window were excluded from the data. Supply \code{0 <= LT < UT}.}
\item{LC, UC}{Lower and upper censoring limits. A censored trial remains
in the data, but its exact time is unknown. Use the same units as \code{rt}
for all four limits. Missing limits take their default values.}
\item{missingness}{Use \code{NA} for a recorded time, \code{1} for a time
below \code{LC}, \code{2} for a time above \code{UC}, or \code{3} when
either tail is possible. Keep \code{response} if the choice is known.}
}
\value{
\code{ddm_likelihood()} returns a vector of densities for recorded times and
probabilities for censored times, on the log scale if requested.

\code{ddm_gradient()} returns a list containing \code{log_likelihood} and a
matrix \code{gradient}. Its rows are observations and its columns are the
partial derivatives of each log likelihood with respect to \code{a}, \code{v},
\code{t0}, \code{z}, \code{sv}, \code{sz} and \code{st0}, in that order.
Sum a column for the derivative with respect to a shared parameter.

An impossible observation has likelihood zero, log likelihood \code{-Inf}
and derivatives \code{NaN}. This includes recorded times at or below
\code{t0} or outside the truncation window. Missing model parameters or
a missing time without a censoring code give \code{NA}.
}
\details{
Supply one value per trial or a single shared value for each input.
The three sources of variability are independent. At zero variability the
right derivative is zero for \code{sv} and \code{sz}. For \code{st0} it
is half the derivative for \code{t0}, since only the upper endpoint moves.

For censoring, code 1 integrates from \code{LT} to \code{LC}, code 2
from \code{UC} to \code{UT}, and code 3 sums these disjoint intervals.
Truncation divides each contribution by the probability of a time between
\code{LT} and \code{UT} across both choices. The gradient includes this
adjustment.

The density uses an image series for short decision times and a sine
series for longer times (Navarro and Fuss, 2009). The derivatives use
the same two series (Hartmann and Klauer, 2021). With variable drift
and starting point, the short-time calculation uses truncated Gaussian
moments (Fernandez, 2026).
}
\section{C++ interface}{
C++17 callers can include \code{<rogR/ddm.h>} with \code{LinkingTo: rogR}.
\code{rogr::log_density(rt, response, a, v, t0, z, sv, sz, st0, score)}
returns one log density. Include \code{<rogR/interval.h>} for
\code{rogr::log_interval(lower, upper, response, a, v, t0, z, sv, sz, st0, score)},
which returns a log probability. For either tail use
\code{rogr::log_tails(lt, lc, uc, ut, response, a, v, t0, z, sv, sz, st0, score)}
with \code{lt <= lc <= uc <= ut}. All three functions take valid inputs and
use response codes 1 for lower, 2 for upper and 0 for either. Pass a
pointer to seven doubles for the log derivatives or omit \code{score}.
For truncation, subtract the log probability and derivatives of the
retained interval with response code 0.
}
\seealso{\code{\link{ddm_simulate}} to generate trials.}
\references{
Ratcliff, R. (1978). A theory of memory retrieval.
\doi{10.1037/0033-295X.85.2.59}.

Ratcliff, R. and McKoon, G. (2008). The diffusion decision model.
\doi{10.1162/neco.2008.12-06-420}.

Navarro, D. J. and Fuss, I. G. (2009). Fast and accurate calculations for
first-passage times in Wiener diffusion models. \doi{10.1016/j.jmp.2009.02.003}.

Hartmann, R. and Klauer, K. C. (2021). Partial derivatives for the
first-passage time distribution in Wiener diffusion models.
\doi{10.1016/j.jmp.2021.102550}.

Fernandez, K. (2026). The first-passage time density for the diffusion model with
variable drift and variable starting point. \doi{10.2139/ssrn.7507587}.
}
\examples{
rt <- c(.41, .60, .52)
response <- c("lower", "upper", "upper")
ddm_likelihood(rt, response, a = 1.4, v = .8, t0 = .2, z = .5, log = TRUE)

fit <- ddm_gradient(rt, response, a = 1.4, v = .8, t0 = .2, z = .5,
                    sv = .4, sz = .2, st0 = .1)
sum(fit$log_likelihood)
colSums(fit$gradient)

# A recorded choice, an unknown choice at 520 ms and a timeout at 800 ms.
# The experiment excluded times below 250 ms.
ddm_gradient(rt = c(.41, .52, NA), response = c("lower", NA, NA),
             a = 1.4, v = .8, t0 = .2, z = .5, LT = .25, UC = .8,
             missingness = c(NA, NA, 2))
}
