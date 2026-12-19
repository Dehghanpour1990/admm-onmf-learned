"""
openloop_baseline.py — 4-parameter open-loop parametric schedule baseline.

Schedule form:
    rho1^k = a1 * b1^k
    eta^k  = a3 * b3^k
    rho2^k = max(2*eta^k, 1.0)

Fitted by grid search on training data (same 8 matrices used for in-domain
learned models). Sits between "Fixed eta" (constant, 1 parameter) and
"Learned-Global" (state-dependent, 115 parameters) in expressiveness.

Requires: validate_admm_onmfv13.py in same directory.
"""
import torch
from validate_admm_onmfv13 import (
    compute_recon, kl_t_update, z_subproblem, dtype,
)


def _pgd_W(W, B1, H, n_inner=20):
    HHt = H @ H.T
    B1Ht = B1 @ H.T
    L = torch.linalg.eigvalsh(HHt).max().clamp(min=1e-8)
    step = 1.0 / L
    for _ in range(n_inner):
        W = torch.clamp(W - step * (W @ HHt - B1Ht), min=0.0)
    return W


def admm_onmf_openloop(X, r, rho1_sched, rho2_sched, eta_sched,
                       loss="fro", penalty="linear",
                       W0=None, H0=None, z_inner=30, w_inner=20):
    """ADMM-ONMF with explicit per-iteration schedules (same block order as v13)."""
    K = len(rho1_sched)
    M, N = X.shape
    W = torch.rand(M, r, dtype=X.dtype) * 0.1 if W0 is None else W0.clone()
    H = torch.rand(r, N, dtype=X.dtype) * 0.1 if H0 is None else H0.clone()
    Z = H.clone(); T = W @ H
    Lam1 = torch.zeros(M, N, dtype=X.dtype)
    Lam2 = torch.zeros(r, N, dtype=X.dtype)

    for k in range(K):
        rho1 = rho1_sched[k]
        rho2 = rho2_sched[k]
        eta = eta_sched[k]

        B1 = T + Lam1 / rho1
        W = _pgd_W(W, B1, H, n_inner=w_inner)
        B2_H = Z + Lam2 / rho2
        lhs = rho1 * (W.T @ W) + rho2 * torch.eye(r, dtype=X.dtype)
        rhs = rho1 * (W.T @ B1) + rho2 * B2_H
        H = torch.linalg.solve(lhs, rhs)

        A_mat = W @ H
        if loss == "fro":
            T = (X + rho1 * A_mat - Lam1) / (rho1 + 1.0)
        elif loss == "l1":
            c = A_mat - Lam1 / rho1; diff = c - X
            T = X + torch.sign(diff) * torch.clamp(diff.abs() - 1.0 / rho1, min=0.0)
        elif loss == "kl":
            T = kl_t_update(X, A_mat, Lam1, rho1)

        B2_Z = H - Lam2 / rho2
        Z = z_subproblem(Z, B2_Z, rho2, eta, n_inner=z_inner, penalty=penalty)

        Lam1 = Lam1 + rho1 * (T - W @ H)
        Lam2 = Lam2 + rho2 * (Z - H)

    return W, H, Z


def make_schedule(a1, b1, a3, b3, K):
    """Build (rho1, rho2, eta) lists of length K with safe growth caps."""
    rho1, eta = [], []
    for k in range(K):
        # cap to avoid explosion at large k (b1^50 would blow up otherwise)
        growth1 = min(b1 ** k, 100.0 / max(a1, 1e-8))
        growth3 = min(b3 ** k, 500.0 / max(a3, 1e-8))
        rho1.append(min(a1 * growth1, 100.0))
        eta.append(min(a3 * growth3, 500.0))
    rho2 = [max(2.0 * e, 1.0) for e in eta]
    return rho1, rho2, eta


def fit_openloop(X_list, r, K=15, loss="fro", verbose=False):
    """Grid search over (a1, b1, a3, b3) minimizing mean recon over X_list."""
    grid = {
        "a1": [1.0, 5.0],            # rho1 initial
        "b1": [1.0, 1.05],           # rho1 growth
        "a3": [1.0, 10.0, 50.0],     # eta initial
        "b3": [1.0, 1.05, 1.15],     # eta growth
    }
    n_configs = 1
    for v in grid.values():
        n_configs *= len(v)

    best_loss = float("inf")
    best_params = None
    with torch.no_grad():
        i = 0
        for a1 in grid["a1"]:
            for b1 in grid["b1"]:
                for a3 in grid["a3"]:
                    for b3 in grid["b3"]:
                        i += 1
                        rho1, rho2, eta = make_schedule(a1, b1, a3, b3, K)
                        losses = []
                        for X in X_list:
                            # use w_inner=10 for speed during grid search
                            W, H, Z = admm_onmf_openloop(
                                X, r, rho1, rho2, eta, loss=loss,
                                z_inner=15, w_inner=10)
                            losses.append(compute_recon(X, W @ Z, loss).item())
                        total = sum(losses) / len(losses)
                        if total < best_loss:
                            best_loss = total
                            best_params = (a1, b1, a3, b3)
                        if verbose and i % 12 == 0:
                            print(f"  [{i:3d}/{n_configs}] "
                                  f"a1={a1} b1={b1} a3={a3} b3={b3}  "
                                  f"loss={total:.2f}")

    if verbose:
        print(f"  Best: params={best_params}  loss={best_loss:.4f}")
    return best_params


def run_openloop(X_test, r, params, K, loss="fro", W0=None, H0=None):
    """Apply fitted open-loop schedule to a test matrix."""
    a1, b1, a3, b3 = params
    rho1, rho2, eta = make_schedule(a1, b1, a3, b3, K)
    return admm_onmf_openloop(X_test, r, rho1, rho2, eta, loss=loss,
                              W0=W0, H0=H0)