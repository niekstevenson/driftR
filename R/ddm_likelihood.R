ddm_likelihood <- function(rt, response, a, v, t0, z, sv = 0, sz = 0,
                           st0 = 0, log = FALSE, quad_tol = 1e-12,
                           quad_rel_tol = 1e-3, series_tol = 1e-9,
                           LT = 0, UT = Inf, LC = 0, UC = Inf, missingness = NA_integer_) {
  .Call(rogR_ddm, rt, response, a, v, t0, z, sv, sz, st0, log,
        quad_tol, quad_rel_tol, series_tol, FALSE, LT, UT, LC, UC, missingness)
}

ddm_gradient <- function(rt, response, a, v, t0, z, sv = 0, sz = 0,
                         st0 = 0, quad_tol = 1e-12, quad_rel_tol = 1e-3,
                         series_tol = 1e-9, LT = 0, UT = Inf, LC = 0, UC = Inf,
                         missingness = NA_integer_) {
  .Call(rogR_ddm, rt, response, a, v, t0, z, sv, sz, st0, TRUE,
        quad_tol, quad_rel_tol, series_tol, TRUE, LT, UT, LC, UC, missingness)
}

ddm_simulate <- function(n, a, v, t0, z, sv = 0, sz = 0, st0 = 0) {
  .Call(rogR_simulate, n, a, v, t0, z, sv, sz, st0)
}
