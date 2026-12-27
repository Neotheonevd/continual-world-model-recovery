"""Recovery-weighted margin correction, plus an optional independent rollout gate.

The row for j=(time, rival first action) is the gradient of
cost(rival)-cost(old action), evaluated on the old history. Costs are minimized.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.stats import binom, beta


def correct(step, margins, grads, harm, n_episodes, strength, keep=.25,
            metric=None, remainder=None, tolerance=1e-8, floor=0.):
    """Solve the strongly convex hinge proximal problem in the note.

    harm is B in [0,1], one row per tested alternative. Use the TOTAL count
    of sampled old-success episodes as n_episodes, including the ones with no
    harmful alternatives. metric is a strictly positive diagonal (default I).
    floor is a nonnegative fixed gap scale. For floor > 0 the solver uses
    r=min(1,m/floor) times the hinge; the constant 1-r in the bound is
    omitted from value. The duality gap still bounds primal suboptimality.
    """
    d = np.asarray(step, float)
    if d.ndim != 1 or d.size == 0:
        raise ValueError("step must be a flat vector")
    h = np.ones_like(d) if metric is None else np.asarray(metric, float)
    m, g, w = [np.asarray(x, float) for x in (margins, grads, harm)]
    q = np.zeros_like(m) if remainder is None else np.asarray(remainder, float)
    if (m.ndim != 1 or w.shape != m.shape or q.shape != m.shape or
            g.shape != (m.size, d.size) or h.shape != d.shape):
        raise ValueError("inconsistent array shapes")
    if not all(np.all(np.isfinite(x)) for x in (d,h,m,g,w,q,strength,keep,n_episodes,tolerance,floor)):
        raise ValueError("non-finite inputs")
    if (min(h) <= 0 or np.any(m <= 0) or np.any((w < 0) | (w > 1)) or
            n_episodes < 1 or strength < 0 or not 0 < keep <= 1 or tolerance <= 0 or floor < 0):
        raise ValueError("invalid hyperparameters, gaps or weights")
    if np.any(q < 0) or np.any(q > (1-keep)*m):
        raise ValueError("remainder too large for zero step to incur zero penalty")
    inv_sqrt = 1/np.sqrt(h)
    g = g * inv_sqrt
    v = d * np.sqrt(h)
    lengths = np.linalg.norm(g,axis=1)
    use = (w > 0) & (lengths > 0)
    if not use.any() or strength == 0:
        return d.copy(), dict(gap=0.,active=0,rows=int(use.sum()),value=0.)
    # Normalize in the whitened metric. Positive row scaling only changes
    # the corresponding dual box and RHS, not the primal optimum.
    A = g[use] / lengths[use,None]
    b = ((1-keep)*m[use]-q[use])/lengths[use]
    cap = (strength/n_episodes) * w[use]*lengths[use]/(keep*np.maximum(m[use],floor))
    lin = b+A@v
    if np.min(lin) >= 0:
        return d.copy(), dict(gap=0.,active=0,rows=len(b),value=0.)
    def objective(z):
        shift = A.T@z
        return 0.5*(shift@shift)+lin@z, A@shift+lin
    def diagnostics(z):
        shift = A.T@z
        slack = A@shift+lin
        primal = .5*(shift@shift)+cap@np.maximum(0,-slack)
        gap = z@np.maximum(slack,0)+(cap-z)@np.maximum(-slack,0)
        return gap,primal,shift
    # Work in the dual, using matrix-vector products rather than forming
    # a full square Gram matrix for all archived alternatives.
    res = minimize(objective,np.zeros(len(b)),jac=True,method="L-BFGS-B",
                   bounds=list(zip(np.zeros_like(cap),cap)),
                   options={"ftol":1e-15,"gtol":1e-12,"maxiter":3000,"maxls":60})
    z = np.clip(res.x,0,cap)
    gap,value,shift = diagnostics(z)
    if gap > tolerance and d.size <= 64:
        # Restart on a growing active set to resolve nearly parallel constraints.
        work = []
        alt = np.zeros_like(z)
        for _ in range(min(96,len(b))):
            grad = A@(A.T@alt)+lin
            grad[work]=np.inf
            if np.min(grad)>=0:
                break
            work.append(int(np.argmin(grad)))
            gram = A[work]@A[work].T
            cost = lin[work]
            sol = minimize(lambda t:(0.5*t@(gram@t)+cost@t,gram@t+cost),alt[work],
                           method="SLSQP", jac=True,bounds=list(zip(np.zeros(len(work)),cap[work])),
                           options={"ftol":1e-14,"maxiter":500})
            alt[work]=np.clip(sol.x,0,cap[work])
            if diagnostics(alt)[0] <= tolerance:
                break
        if diagnostics(alt)[0]<gap:
            z=alt
            gap,value,shift=diagnostics(z)
    if gap > tolerance:
        # Polish with exact coordinate minimization since each row has norm 1.
        for _ in range(3000):
            slack = A@shift+lin
            violations = z*np.maximum(slack,0)+(cap-z)*np.maximum(-slack,0)
            if violations.sum() <= tolerance:
                break
            i = int(np.argmax(violations))
            new = np.clip(z[i]-slack[i],0,cap[i])
            shift += (new-z[i])*A[i]
            z[i] = new
        gap,value,shift = diagnostics(z)
    if gap > tolerance and len(z) <= 64:
        # On small, nearly parallel sets, refit the free dual variables
        # jointly with the box-bound coordinates held fixed.
        free = (z > 0) & (z < cap)
        if free.any():
            rows = A[free]
            fixed = A[~free].T @ z[~free]
            rhs = -lin[free] - rows @ fixed
            trial = z.copy()
            trial[free] = np.clip(np.linalg.lstsq(rows @ rows.T, rhs, rcond=None)[0], 0, cap[free])
            candidate = diagnostics(trial)
            if candidate[0] < gap:
                z = trial
                gap,value,shift = candidate
    if gap > tolerance:
        raise RuntimeError(f"duality gap {gap:g} above tolerance; reject proposal or solve more accurately")
    return (v+shift)*inv_sqrt, dict(gap=float(gap),active=int((z>1e-11).sum()),
                                    rows=len(b),value=float(value))


def select(failures, utility, risk=.10, delta=.05):
    """Frozen finite menu, fresh iid old-success rows, old at column zero.

    Each entry in failures is 1 iff the corresponding deployment failed.
    utility is a larger-is-better independently measured new-task score.
    The old model is the deterministic fallback. Ties favor earlier entries.
    """
    f = np.asarray(failures)
    u = np.asarray(utility, float)
    if (f.ndim != 2 or f.shape[1]<2 or not len(f) or u.shape != (f.shape[1],)
            or not np.all(np.isfinite(u)) or not 0 < risk < 1 or not 0 < delta < 1
            or np.any((f != 0) & (f != 1)) or np.any(f[:,0])):
        raise ValueError("check iid rollout matrix, old fallback, scores and budgets")
    n, k = len(f), f.shape[1]-1
    errors = f[:,1:].sum(axis=0).astype(int)
    # Exact lower-tail tests for the null R>=risk, uniformly over the menu.
    p = binom.cdf(errors,n,risk)
    ok = np.r_[True,p<=delta/k]
    ub = np.ones(k+1)
    ub[0] = 0
    valid = errors<n
    ub[1:][valid] = beta.ppf(1-delta/k,errors[valid]+1,n-errors[valid])
    j = int(np.argmax(np.where(ok,u,-np.inf)))
    return j,dict(accepted=ok.tolist(),upper=ub.tolist(),counts=[0]+errors.tolist())
