ddm_likelihood <- function(rt, response, a, v, t0, z, sv = 0, sz = 0,
                           st0 = 0, log = FALSE, quad_tol = 1e-12,
                           quad_rel_tol = 1e-3,
                           series_tol = 1e-9) {
  .Call(`_driftR_ddm_likelihood_cpp`, rt, response, a, v, t0, z, sv, sz,
        st0, log, quad_tol, quad_rel_tol, series_tol)
}
