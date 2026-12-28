library(rogR)

# With zero drift and a centred start the two densities coincide.
rt <- c(.06, .3, 1)
k <- seq(1, 21, by = 2)
exact <- vapply(rt, function(t) {
  sum(pi * k * sin(k * pi / 2) * exp(-k^2 * pi^2 * t / 2))
}, numeric(1))
p <- ddm_likelihood(rt, c(1, 2, NA), 1, 0, 0, .5)
stopifnot(max(abs(p - exact * c(1, 1, 2))) < 1e-8)

choice <- factor(c("upper", "lower"), levels = c("upper", "lower"))
stopifnot(identical(ddm_likelihood(.5, choice, 1, .8, .2, .4),
                    ddm_likelihood(.5, 2:1, 1, .8, .2, .4)))

# Left and right censoring partition the retained interval.
p <- ddm_likelihood(NA, NA, 1.4, .8, .2, .45, .5, .2, .1,
                    LT = .28, UT = 1.5, LC = .6, UC = .6,
                    missingness = 1:2, quad_rel_tol = 1e-8)
stopifnot(abs(sum(p) - 1) < 1e-7)

# Check the score of each observation, including the truncation correction.
data <- list(rt = c(.37, .82, NA, NA, NA), response = c(2, NA, 1, NA, 2),
             missingness = c(NA, NA, 1:3), LT = .28, LC = .4, UC = 1, UT = 1.5,
             quad_rel_tol = 1e-8)
par <- c(a = 1.4, v = .8, t0 = .2, z = .45, sv = .5, sz = .2, st0 = .1)
loglik <- function(x) do.call(ddm_likelihood, c(data, x, log = TRUE))
g <- do.call(ddm_gradient, c(data, par))
fd <- apply(diag(7) * 1e-6, 2, function(h) (loglik(par + h) - loglik(par - h)) / 2e-6)
stopifnot(identical(colnames(g$gradient), names(par)),
          max(abs(g$log_likelihood - loglik(par))) < 1e-10,
          max(abs(g$gradient - fd)) < 1e-5)

# At zero drift P(upper) = z and E(decision time) = a^2 z (1 - z).
set.seed(42)
x <- ddm_simulate(40000, 1, 0, .2, .3)
stopifnot(abs(mean(x$response == 2) - .3) < .015, abs(mean(x$rt) - .41) < .01)

# Joint probabilities for both choices, with all three sources of variability.
x <- do.call(ddm_simulate, c(list(n = 40000), par))
p <- do.call(ddm_likelihood, c(list(rt = NA, response = 1:2, LC = .6, missingness = 1), par))
observed <- tabulate(x$response[x$rt < .6], nbins = 2) / nrow(x)
stopifnot(max(abs(observed - p)) < .015)
