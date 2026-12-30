# rogR

Simulate two-choice decisions and evaluate their likelihood under the
drift diffusion model. The package is named after Roger Ratcliff.

* `ddm_simulate()` draws response times and choices.
* `ddm_likelihood()` returns one likelihood or log likelihood per trial.
* `ddm_gradient()` returns the log likelihood and its derivatives with
  respect to all seven parameters in a single call.

All three functions support across-trial variability in drift rate,
starting point and non-decision time. The likelihood and gradient also
handle missing choices, censoring and truncation.

## A four-trial example

Times are in seconds. A positive drift rate favours the upper boundary.
On the last trial the response time was recorded but the choice was lost.

```r
library(rogR)

rt <- c(.41, .60, .52, .78)
response <- c("upper", "lower", "upper", NA)

ddm_likelihood(rt, response, a = 1.4, v = .8, t0 = .2, z = .5)

result <- ddm_gradient(rt, response, a = 1.4, v = .8, t0 = .2, z = .5)
sum(result$log_likelihood)
colSums(result$gradient)
```

See `vignette("rogR")` for a worked example and a speed comparison with
WienR. `vignette("missingness")` covers missing choices, timeouts and
truncation. `vignette("mathematics")` gives the derivations.

## Installation

Install the development version from GitHub with a C++17 compiler.

```r
install.packages("pak")
pak::pak("niekstevenson/driftR")
```

Only the benchmark needs WienR.
