import numpy as np

# ============================================================
# COSMO-SAC constants (Lin & Sandler 2002)
# ============================================================

# sigma grid used by sigma profile: -0.025 ~ 0.025 e/A^2, 51 bins
# NOTE: must match the grid the mentor's sigma-profile generator used.
# The mentor file columns sigma_profile0..50_in_A^2 correspond exactly to
# these 51 bins, and store *raw area (A^2)* per bin (NOT normalized).
SIGMA_GRID = np.linspace(-0.025, 0.025, 51)

Q0 = 79.53          # standard COSMO surface area [A^2]
R0 = 66.69          # standard COSMO volume [A^3]
Z_COORD = 10.0      # coordination number
C_HB = 85580.0      # hydrogen bonding constant [kcal A^4 / mol / e^2]
SIGMA_HB = 0.0084   # hydrogen bonding threshold [e/A^2]
AEFFPRIME = 7.5     # effective contact area [A^2]

# kcal/(mol K) -- this R pairs with DELTAW/C_HB (kcal units).
# It is NOT the R used to build sle_rhs (that one must match Hfus units;
# sle_rhs is dimensionless and precomputed upstream -- see solve_sle docstring).
R_KCAL = 8.3144598 / 4184.0

# electrostatic interaction parameter
_EPS_LS = 3.667
_E0 = 2.395e-4
_FPOL = (_EPS_LS - 1.0) / (_EPS_LS + 0.5)
ALPHA_PRIME = _FPOL * (0.3 * AEFFPRIME ** 1.5) / _E0

# ============================================================
# COSMO-SAC segment interaction matrix
# ============================================================

# DELTAW[m,n]: interaction energy between segments with sigma_m and sigma_n
_sm = np.tile(SIGMA_GRID, (len(SIGMA_GRID), 1))
_sn = np.tile(SIGMA_GRID[:, None], (1, len(SIGMA_GRID)))

_acc = np.tril(_sn) + np.triu(_sm, 1)
_don = np.tril(_sm) + np.triu(_sn, 1)

DELTAW = (
    (ALPHA_PRIME / 2) * (_sm + _sn) ** 2
    + C_HB * np.maximum(0, _acc - SIGMA_HB)
    * np.minimum(0, _don + SIGMA_HB)
)

# ============================================================
# COSMO-SAC activity coefficient calculation
# ============================================================

# Exact-bytes memoization for get_Gamma.
# Inside the SLE fixed-point loop the *pure-component* segment activity
# Gamma(T, psigma_i) is recomputed with byte-identical inputs every iteration.
# Caching on exact bytes (no rounding) is a correctness-preserving speedup:
# identical input -> identical output. Mixture profiles change each iteration
# so they just miss the cache; a size cap keeps memory bounded.
_GAMMA_CACHE = {}
_GAMMA_CACHE_MAX = 500_000


def clear_gamma_cache():
    """Drop memoized segment-activity results (e.g. between runs)."""
    _GAMMA_CACHE.clear()


def get_Gamma(T, psigma, tol=1e-8, max_iter=500, use_cache=True):
    """
    Solve segment activity coefficient Gamma.

    Parameters
    ----------
    T : float
        Temperature [K]
    psigma : ndarray
        Normalized sigma profile (sum = 1)
    use_cache : bool
        Reuse results for byte-identical (T, psigma) inputs.

    Returns
    -------
    Gamma : ndarray
        Segment activity coefficients
    """
    psigma = np.asarray(psigma, float)

    if use_cache:
        key = (float(T), psigma.tobytes())
        cached = _GAMMA_CACHE.get(key)
        if cached is not None:
            return cached

    Gamma = np.ones_like(psigma)

    # AA[m,n] = p(sigma_n) * exp(-DELTAW[m,n] / RT)
    AA = np.exp(-DELTAW / (R_KCAL * T)) * psigma

    for _ in range(max_iter):
        Gamma_new = 1.0 / np.sum(AA * Gamma, axis=1)
        diff = np.max(np.abs((Gamma - Gamma_new) / Gamma))
        # damping prevents oscillation
        Gamma = (Gamma_new + Gamma) / 2
        if diff < tol:
            break

    if use_cache:
        if len(_GAMMA_CACHE) > _GAMMA_CACHE_MAX:
            _GAMMA_CACHE.clear()
        _GAMMA_CACHE[key] = Gamma

    return Gamma


def lngamma_residual(T, xs, profs, i):
    """
    Residual contribution of ln(gamma).

    `profs` are RAW per-bin areas (A^2); normalization happens here.
    """
    xs = np.asarray(xs, float)
    profs = np.asarray(profs, float)

    # mixture sigma profile: mole-fraction weighted surface-area distribution
    psigma_mix = ((xs[:, None] * profs).sum(axis=0)
                  / (xs * profs.sum(axis=1)).sum())
    lnGamma_mix = np.log(get_Gamma(T, psigma_mix))

    # pure component i
    psigma_i = profs[i] / profs[i].sum()
    lnGamma_i = np.log(get_Gamma(T, psigma_i))

    A_i = profs[i].sum()  # total COSMO surface area of component i
    return A_i / AEFFPRIME * np.sum(psigma_i * (lnGamma_mix - lnGamma_i))


def lngamma_combinatorial(xs, profs, volumes, i):
    """
    Combinatorial contribution of ln(gamma) (size/shape term).
    """
    xs = np.asarray(xs, float)
    profs = np.asarray(profs, float)
    volumes = np.asarray(volumes, float)

    q = profs.sum(axis=1) / Q0
    r = volumes / R0

    theta = xs[i] * q[i] / np.dot(xs, q)
    phi = xs[i] * r[i] / np.dot(xs, r)

    l = Z_COORD / 2 * (r - q) - (r - 1)

    return (np.log(phi / xs[i]) + Z_COORD / 2 * q[i] * np.log(theta / phi)
            + l[i] - phi / xs[i] * np.dot(xs, l))


def get_lngamma(T, xs, profs, volumes, i):
    """Total ln(gamma) = residual + combinatorial."""
    return (lngamma_residual(T, xs, profs, i)
            + lngamma_combinatorial(xs, profs, volumes, i))


# ============================================================
# SLE fixed-point solver
# ============================================================

def solve_sle(
    T,
    sle_rhs,
    profs,
    volumes,
    x0=None,
    tol=1e-6,
    max_iter=100,
    damping=0.5,
):
    """
    Solve solid-liquid equilibrium:

        ln(x * gamma) = sle_rhs

    where gamma depends on composition x (implicit -> fixed-point iteration).

    Parameters
    ----------
    T : float
        Temperature [K]
    sle_rhs : float
        Precomputed, DIMENSIONLESS right-hand side, e.g.
            -Hfus/R * (1/T - 1/Tm)
        The R used here MUST match the units of Hfus (gas constant; unrelated to
        R_KCAL inside COSMO-SAC). Computed upstream.
    profs : array-like, shape (2, 51)
        [solute_sigma_profile, solvent_sigma_profile], RAW per-bin areas (A^2).
    volumes : array-like, shape (2,)
        [solute_volume, solvent_volume] in A^3.
    x0 : float, optional
        Initial solubility guess (mole fraction). Defaults to ideal exp(sle_rhs).
    damping : float
        Log-space step damping in (0, 1].

    Returns
    -------
    dict:
        x_solubility     mole-fraction solubility
        ln_x_solubility  ln of the above (TRAINING TARGET; use this directly
                         instead of log(x) to avoid log(0) issues)
        ln_gamma         solute ln(gamma) at the returned composition
        converged        bool
        iterations       int
    """
    # ideal solubility init: assume gamma = 1
    ln_x = float(sle_rhs) if x0 is None else float(np.log(x0))
    ln_gamma = np.nan

    for step in range(max_iter):
        x = float(np.clip(np.exp(ln_x), 1e-12, 1.0 - 1e-12))
        xs = np.array([x, 1.0 - x])

        ln_gamma = get_lngamma(T, xs, profs, volumes, 0)  # solute = component 0

        if not np.isfinite(ln_gamma):
            # activity model blew up (bad profile etc.) -- fail cleanly
            return {
                "x_solubility": np.nan,
                "ln_x_solubility": np.nan,
                "ln_gamma": float(ln_gamma) if np.isfinite(ln_gamma) else np.nan,
                "converged": False,
                "iterations": step + 1,
            }

        ln_x_new = float(sle_rhs) - ln_gamma

        if abs(ln_x_new - ln_x) < tol:
            ln_x_final = min(ln_x_new, 0.0)  # mole-fraction solubility <= 1
            return {
                "x_solubility": float(np.exp(ln_x_final)),
                "ln_x_solubility": ln_x_final,
                "ln_gamma": float(ln_gamma),
                "converged": True,
                "iterations": step + 1,
            }

        ln_x = (1.0 - damping) * ln_x + damping * ln_x_new

    ln_x_final = min(ln_x, 0.0)
    return {
        "x_solubility": float(np.exp(ln_x_final)),
        "ln_x_solubility": ln_x_final,
        "ln_gamma": float(ln_gamma),
        "converged": False,
        "iterations": max_iter,
    }