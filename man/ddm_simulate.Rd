\name{ddm_simulate}
\alias{ddm_simulate}
\title{Simulate response times and choices}
\description{
Draw independent trials from the drift diffusion model. The output columns
can be passed directly to \code{\link{ddm_likelihood}} or \code{\link{ddm_gradient}}.
}
\usage{
ddm_simulate(n, a, v, t0, z, sv = 0, sz = 0, st0 = 0)
}
\arguments{
\item{n}{Number of trials.}
\item{a}{Positive boundary separation.}
\item{v}{Mean drift rate. Positive drift favours the upper boundary.}
\item{t0}{Minimum non-decision time in seconds.}
\item{z}{Starting point as a fraction of \code{a} from the lower boundary.}
\item{sv}{Standard deviation of normally distributed drift rates.}
\item{sz}{Width of the uniform distribution centred on \code{z}.
Both endpoints must be strictly between 0 and 1.}
\item{st0}{Width of the uniform distribution from \code{t0} to \code{t0 + st0}.}
}
\value{
A data frame with \code{n} rows. Each row gives the complete response time
\code{rt} in seconds and the boundary reached, \code{response} (1 for lower,
2 for upper).
}
\details{
Each parameter can be a single value or a vector of length \code{n}.
The diffusion standard deviation is one. Use \code{set.seed()} for
reproducible simulations.

For each trial the simulator draws the drift and starting point once.
It proposes a boundary in proportion to its probability of ever being hit
in isolation. The proposed time follows the corresponding one-boundary
first-passage distribution. The ratio of the two-boundary density to
the one-boundary density gives the probability of accepting the pair.
On rejection the simulator proposes another pair for the same trial.
At most two proposals are needed on average, including at zero drift.
}
\section{C++ interface}{
Include \code{<rogR/simulate.h>} with \code{LinkingTo: rogR}. Create one
\code{rogr::Simulator sim} per random stream. Supply a callable
\code{uniform} returning independent uniform draws in (0, 1). Use
\code{unif_rand} inside an R RNG scope on the main thread, or a worker's
own generator for parallel simulation. For each trial call
\code{sim.prepare(uniform, a, v, z, sv, sz)}, then
\code{double rt = sim.draw(uniform, response, t0, st0)}, where
\code{response} is an \code{int} receiving 1 or 2. Supply valid parameters. With fixed drift and
starting point (\code{sv = sz = 0}), prepare once per distinct set of
\code{a}, \code{v} and \code{z} and draw repeatedly.
}
\references{
Michael, J. R., Schucany, W. R. and Haas, R. W. (1976).
Generating random variates using transformations with multiple roots.
\doi{10.1080/00031305.1976.10479147}.

Drugowitsch, J. (2016). Fast and accurate Monte Carlo sampling of
first-passage times from Wiener diffusion models. \doi{10.1038/srep20490}.
}
\examples{
set.seed(42)
v <- rep(c(-.8, .8), each = 100)
x <- ddm_simulate(200, a = 1.4, v = v, t0 = .2, z = .5, sv = .4)
tapply(x$response == 2, v, mean)
}
