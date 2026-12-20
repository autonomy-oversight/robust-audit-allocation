# Theory for the TMLR extension (WP5)

Summary of the results in the paper's theory section, with the checks in `scripts/wp5_checks.py`
(output: `results/tmlr/wp5/`). Notation as in the workshop paper: K strata, types t in T, stratum distribution F_t of
type t, stratum masses n_k, budget B, stratum policy pi in [0, 1]^K, per-type recall D_t(pi) = F_t . pi.

## Proposition 1: few exceptional strata (T5.1, T5.2)

At every vertex of the robust LP (rho = 1, any kappa) and of its per-type-radius variant, at most |T| strata have a
probability outside {0, 1, l, u}; with kappa = 0, at most |T| strata are fractional.

Proof (column argument). The K + 3 variables (pi, z, u, l) have a full-rank set of active constraints at a vertex. A
free stratum (value not in {0, 1, l, u}) has no active box or link constraint, so its column is nonzero only in type
and budget rows; z appears only in type rows. The |F| + 1 columns of the free strata and z are independent but live
in at most |T| + 1 rows, so |F| <= |T|. This replaces the workshop paper's argument, which covered kappa = 0 only.

Check: 90 fits (3 environments x 2 workers x 3 budgets x {kappa 0, .02, .05, .1, per-type radius}), at most 4
exceptions, never above |T| = 4.

## Lemma 1 and Theorem 1: finite-sample certificate (T5.3)

Assumptions: (A1) strata fixed independently of the labels; (A2) given the types, strata of type-t decisions each
follow F_t, independent across task clusters, arbitrary dependence within a cluster.

Radii (with probability >= 1 - delta, TV(F_hat_t, F_t) <= kappa_t for all t at once):
- independent case (at most one type-t decision per cluster), from the L1 deviation inequality of Weissman et al.
  (2003): kappa_t = min{1, sqrt((K ln 2 + ln(|T|/delta)) / (2 n_t))};
- cluster case, n_eff = n_t^2 / sum_c m_tc^2: E||F_hat - F||_1 <= sqrt(K / n_eff) (variance bound, Cauchy-Schwarz),
  and McDiarmid's inequality with differences 2 m_tc / n_t gives
  kappa_t = min{1, sqrt(K / n_eff) / 2 + sqrt(ln(|T|/delta) / (2 n_eff))}.

Certificate: on that event, D_t(pi) >= F_hat_t . pi - kappa_t (u - l) for every feasible pi at once, so the LP's
optimal z* lower-bounds min_t D_t(pi_hat). After rescaling p = min(1, c pi_hat), worst-type recall >= min(1, c) z*.

Proposition 2: z* >= B always (uniform auditing is feasible with zero spread), and z* = B if some kappa_t = 1 (e.g. a
type without labels). The certificate falls back to random auditing rather than below it.

Checks:
- Hotel and restaurant: every task holds at most one decision of each type per worker, so the independent radius
  applies. Errands: up to 7 spontaneous and 3 buried violations per episode, so only the cluster radius is justified.
- Simulated coverage (task clusters resampled from each full table, 2,000 reps, shares 0.1 to 1.0): at least 0.991
  for the independent radius, 1.000 for the cluster radius; realized TV is about 0.2 to 0.5 times the radius.
- Labels needed: n_t >= (K ln 2 + ln(|T|/delta)) / (2 kappa^2), about 740 per type for kappa = 0.1 and K = 15
  (see also the exploratory labels-needed analysis).

## Proposition 3: invariance under a shift in the violation mix

Under label shift (type and compliant shares change, each F_t unchanged), every fixed stratum policy keeps its
per-type recall; only its audit rate changes (deployment stratum masses are a mixture with the new shares). The
certificate carries over with the deployment rescaling factor. Top-B ranking moves its threshold with the deployment
mix and is fit to the calibration mix; the nominal LP (rho = 0) weights types by calibration shares; the max-min LP
depends on the calibration mix only through the stratum masses in the budget. This is the mechanism behind WP3.

## Limits

(A1) is only approximately met when strata are fit on the same labeled sample (as in WP6). (A2) treats strata of
type-t decisions as draws from F_t given the types, which is a modeling assumption. The bounds are conservative by a
factor of two or more on our data.
