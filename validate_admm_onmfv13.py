"""
Validation implementation (v13):
  ADMM-ONMF vs SNCP vs Learned-Hyperparameter ADMM

Changes since v12:
  1. Exp 8: continuation enabled during frozen refinement
     (use_continuation=True, eta_growth=1.05, eta_max=500, adapt_rho2=True)
     so eta can grow from ~45 to ~500 and compete with the data-fit term.
  2. Exp 8: Fixed baselines now use use_continuation=False, init_eta=X
     so "Fixed(eta=100)" is genuinely constant eta=100 (was min(110, 5)=5).
  3. Exp 8: added Fixed_cont_to_500 for fair comparison to Learned+cont.
  4. Exp 6/9: Fixed@15 (eta=X) uses use_continuation=False for consistency.
  5. Exp 3: Fixed(eta=X) uses use_continuation=False for clarity.

Run:  python validate_admm_onmfv13.py
"""
import time
import csv
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import adjusted_rand_score

torch.manual_seed(42)
np.random.seed(42)
dtype = torch.float64


# ============================================================
# 1. Utilities  (unchanged from v12)
# ============================================================

def orth_penalty(Z, penalty="linear"):
    one = Z.sum(dim=0); sq = (Z ** 2).sum(dim=0); s = one ** 2 - sq
    if penalty == "linear":   return 0.5 * s.sum()
    if penalty == "squared":  return 0.5 * (s ** 2).sum()
    raise ValueError(penalty)


def orth_penalty_grad(Z, penalty="linear"):
    one = Z.sum(dim=0, keepdim=True); sq = (Z ** 2).sum(dim=0, keepdim=True)
    s = one ** 2 - sq
    if penalty == "linear":   return one - Z
    if penalty == "squared":  return 2.0 * s * (one - Z)
    raise ValueError(penalty)


def normalized_orth(Z, eps=1e-12):
    one = Z.sum(dim=0); sq = (Z ** 2).sum(dim=0); s = one ** 2 - sq
    return ((s ** 2) / (sq ** 2 + eps)).mean()


def project_row_ball(Z, eps=1e-12):
    Z_pos = torch.clamp(Z, min=0.0)
    norms = torch.sqrt((Z_pos ** 2).sum(dim=1, keepdim=True) + eps)
    return Z_pos / torch.clamp(norms, min=1.0)


def proj_nonneg(W):
    return torch.clamp(W, min=0.0)


def ridge_solve_W(A, H, r, eps_rel=1e-6):
    eps = eps_rel * (H ** 2).sum().item() + 1e-12
    HHt = H @ H.T + eps * torch.eye(r, dtype=A.dtype)
    return proj_nonneg(A @ torch.linalg.solve(HHt, H).T)


def update_W_pgd(W, B1, H, n_inner=20):
    HHt = H @ H.T
    B1Ht = B1 @ H.T
    L = torch.linalg.eigvalsh(HHt).max().clamp(min=1e-8)
    step = 1.0 / L
    for _ in range(n_inner):
        W = torch.clamp(W - step * (W @ HHt - B1Ht), min=0.0)
    return W


def standardize_features(feat):
    mean = feat.mean(dim=0, keepdim=True)
    std = torch.std(feat, dim=0, keepdim=True, unbiased=False) + 1e-6
    return (feat - mean) / std


def to_numpy(x):
    return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)


def prepare_data(X, loss="fro", eps=1e-10):
    if loss == "fro":      scale = torch.sqrt((X ** 2).mean() + eps)
    elif loss == "l1":     scale = X.abs().mean() + eps
    elif loss == "kl":     scale = X.mean() + eps
    else: raise ValueError(f"Unknown loss {loss}")
    X_norm = X / scale
    if loss == "kl": X_norm = X_norm.clamp(min=1e-4)
    return X_norm, scale.item()


def kl_div_elementwise(X, Y, eps=1e-10):
    Y_safe = torch.clamp(Y, min=eps)
    log_term = torch.where(X > 0, X * torch.log((X + eps) / Y_safe),
                            torch.zeros_like(X))
    return log_term - X + Y_safe


def compute_recon(X, Y, loss):
    if loss == "fro": return ((X - Y) ** 2).sum()
    if loss == "l1":  return (X - Y).abs().sum()
    if loss == "kl":  return kl_div_elementwise(X, Y).sum()
    raise ValueError(loss)


def kl_t_update(X, A, Lam, rho, eps=1e-10):
    c = 1.0 + Lam - rho * A
    disc = (c ** 2 + 4.0 * rho * X).clamp(min=0.0)
    return ((-c + torch.sqrt(disc)) / (2.0 * rho)).clamp(min=eps)


# ============================================================
# 2. Z-subproblem  (unchanged)
# ============================================================

def z_subproblem(Z, B2, rho2, eta, n_inner=30, penalty="linear"):
    K, N = Z.shape
    if torch.is_tensor(eta) and eta.dim() == 1:   eta_row = eta.unsqueeze(0)
    elif torch.is_tensor(eta) and eta.dim() == 0: eta_row = eta.view(1, 1)
    else:                                          eta_row = torch.tensor(eta, dtype=Z.dtype).view(1, 1)
    rho2_val = rho2.item() if torch.is_tensor(rho2) else float(rho2)
    for _ in range(n_inner):
        gp = eta_row * orth_penalty_grad(Z, penalty) + rho2 * (Z - B2)
        if penalty == "linear":
            L_j = rho2_val + eta_row * (K - 1)
        else:
            s = Z.sum(0, keepdim=True) ** 2 - (Z ** 2).sum(0, keepdim=True)
            s_max = max(s.abs().max().item(), 1.0)
            L_j = rho2_val + 4.0 * eta_row * s_max
        step = 1.0 / L_j.clamp(min=1e-8)
        Z_new = project_row_ball(Z - step * gp)
        if ((Z_new - Z) ** 2).sum().item() < 1e-14:
            return Z_new
        Z = Z_new
    return Z


# ============================================================
# 3. ADMM-ONMF  (unchanged; use_continuation now respected)
# ============================================================

def admm_onmf(X, r, rho1=1.0, rho2=1.0, eta_init=0.1, eta_growth=1.1,
              eta_max=5.0, n_iters=300, loss="fro", penalty="linear",
              W0=None, H0=None, Z0=None, T0=None, Lam1_0=None, Lam2_0=None,
              z_inner=30, w_inner=20, use_continuation=True,
              init_eta=None, init_eta_vec=None,
              adapt_rho2=True, rho2_floor_factor=2.0,
              track_ari=None, track_every=5, return_traj=False, return_rho2=False):
    M, N = X.shape
    W = torch.rand(M, r, dtype=X.dtype) * 0.1 if W0 is None else W0.clone()
    H = torch.rand(r, N, dtype=X.dtype) * 0.1 if H0 is None else H0.clone()
    Z = H.clone() if Z0 is None else Z0.clone()
    T = (W @ H) if T0 is None else T0.clone()
    Lam1 = torch.zeros(M, N, dtype=X.dtype) if Lam1_0 is None else Lam1_0.clone()
    Lam2 = torch.zeros(r, N, dtype=X.dtype) if Lam2_0 is None else Lam2_0.clone()
    if init_eta_vec is not None:
        eta = init_eta_vec.clone(); use_continuation = False
    elif init_eta is not None: eta = init_eta
    else: eta = eta_init

    rho2_current = rho2
    history, traj = [], []
    X_norm = X.norm().item()

    for k in range(n_iters):
        if adapt_rho2 and use_continuation:
            eta_scalar = float(eta) if not torch.is_tensor(eta) else eta.max().item()
            rho2_needed = max(rho2, rho2_floor_factor * eta_scalar)
            if rho2_needed > rho2_current:
                rho2_current = rho2_needed

        B1 = T + Lam1 / rho1
        W = update_W_pgd(W, B1, H, n_inner=w_inner)

        B2_H = Z + Lam2 / rho2_current
        lhs = rho1 * (W.T @ W) + rho2_current * torch.eye(r, dtype=X.dtype)
        rhs = rho1 * (W.T @ B1) + rho2_current * B2_H
        H = torch.linalg.solve(lhs, rhs)

        A_mat = W @ H
        if loss == "fro":
            T = (X + rho1 * A_mat - Lam1) / (rho1 + 1.0)
        elif loss == "l1":
            c = A_mat - Lam1 / rho1; diff = c - X
            T = X + torch.sign(diff) * torch.clamp(diff.abs() - 1.0 / rho1, min=0.0)
        elif loss == "kl":
            T = kl_t_update(X, A_mat, Lam1, rho1)
        else:
            raise ValueError(loss)

        B2_Z = H - Lam2 / rho2_current
        Z = z_subproblem(Z, B2_Z, rho2_current, eta, n_inner=z_inner, penalty=penalty)

        Lam1 = Lam1 + rho1 * (T - W @ H)
        Lam2 = Lam2 + rho2_current * (Z - H)

        if use_continuation:
            if torch.is_tensor(eta) and eta.dim() == 1:
                eta = torch.clamp(eta * eta_growth, max=eta_max)
            else:
                eta = min(eta * eta_growth, eta_max)

        if k % 50 == 0 or k == n_iters - 1:
            history.append((k, compute_recon(X, W @ Z, loss).item(),
                            orth_penalty(Z, penalty).item(), rho2_current))

        if track_ari is not None and (k % track_every == 0 or k == n_iters - 1):
            pred = Z.argmax(dim=0).detach().cpu().numpy()
            ari = adjusted_rand_score(to_numpy(track_ari), pred)
            rel = ((X - W @ Z).norm() / X_norm).item() if X_norm > 0 else 0.0
            traj.append((k, ari, rel, orth_penalty(Z, penalty).item(),
                         float(eta) if not torch.is_tensor(eta) else eta.max().item()))

    if return_traj:  return W, H, Z, T, Lam1, Lam2, history, traj
    if return_rho2:  return W, H, Z, T, Lam1, Lam2, rho2_current, history
    return W, H, Z, T, Lam1, Lam2, history


# ============================================================
# 4. SNCP  (unchanged)
# ============================================================

def sncp_onmf(X, r, n_iters=300, beta_init=0.01, beta_growth=1.1,
              beta_max=100.0, penalty="linear",
              W0=None, H0=None, H_inner=10,
              track_ari=None, track_every=5, return_traj=False):
    M, N = X.shape
    W = torch.rand(M, r, dtype=X.dtype) * 0.1 if W0 is None else W0.clone()
    H = torch.rand(r, N, dtype=X.dtype) * 0.1 if H0 is None else H0.clone()
    beta = beta_init; history, traj = [], []
    X_norm = X.norm().item()

    for k in range(n_iters):
        W = ridge_solve_W(X, H, r)
        L_W = torch.linalg.eigvalsh(W.T @ W).max().item() + 1e-8
        if penalty == "linear":
            L_H = L_W + beta * r
        else:
            s_max = max(((H.sum(0) ** 2 - (H ** 2).sum(0)).abs().max().item()), 1.0)
            L_H = L_W + beta * 4.0 * s_max
        step_H = 1.0 / L_H
        for _ in range(H_inner):
            grad_L = W.T @ (W @ H - X)
            grad_P = beta * orth_penalty_grad(H, penalty)
            H = project_row_ball(H - step_H * (grad_L + grad_P))
        beta = min(beta * beta_growth, beta_max)

        if k % 50 == 0 or k == n_iters - 1:
            history.append((k, ((X - W @ H) ** 2).sum().item(),
                            orth_penalty(H, penalty).item()))

        if track_ari is not None and (k % track_every == 0 or k == n_iters - 1):
            pred = H.argmax(dim=0).detach().cpu().numpy()
            ari = adjusted_rand_score(to_numpy(track_ari), pred)
            rel = ((X - W @ H).norm() / X_norm).item() if X_norm > 0 else 0.0
            traj.append((k, ari, rel, orth_penalty(H, penalty).item()))

    if return_traj:  return W, H, history, traj
    return W, H, history


# ============================================================
# 5. Learned ADMM  (unchanged)
# ============================================================

class LearnedADMM(nn.Module):
    def __init__(self, r, feat_dim, use_sample=True, penalty="linear", loss="fro"):
        super().__init__()
        self.r = r; self.use_sample = use_sample
        self.penalty = penalty; self.loss = loss
        self.global_mlp = nn.Sequential(nn.Linear(3, 16), nn.Tanh(), nn.Linear(16, 3))
        self.sample_mlp = nn.Sequential(nn.Linear(feat_dim, 16), nn.Tanh(),
                                         nn.Linear(16, 1)) if use_sample else None

    def forward_step(self, X, W, H, Z, T, Lam1, Lam2, k, K,
                     return_eta_j=False, return_info=False):
        M, N = X.shape; r = self.r
        res = compute_recon(X, W @ Z, self.loss) / (M * N)
        op = normalized_orth(Z)
        glob_feat = torch.stack([torch.log(res + 1e-8), torch.log(op + 1e-8),
                                  torch.tensor(k / K, dtype=X.dtype)])
        g = self.global_mlp(glob_feat)
        rho1 = torch.sigmoid(g[0]) * 10.0 + 0.1
        eta_base = 10.0 ** (torch.sigmoid(g[2]) * 4.0 - 2.0)
        rho2_raw = torch.sigmoid(g[1]) * 10.0 + 0.5
        rho2 = torch.maximum(rho2_raw * (1.0 + 0.5 * eta_base), 2.0 * eta_base)

        if self.use_sample:
            A = T + Lam1 / rho1
            msg = W.T @ A
            orth_viol = (Z.sum(dim=0)) ** 2 - (Z ** 2).sum(dim=0)
            wh = W @ H
            if self.loss == "fro": res_j = ((X - wh) ** 2).sum(dim=0)
            elif self.loss == "l1": res_j = (X - wh).abs().sum(dim=0)
            elif self.loss == "kl": res_j = kl_div_elementwise(X, wh).sum(dim=0)
            feat = torch.cat([H, Z, msg, orth_viol.unsqueeze(0),
                              res_j.unsqueeze(0)], dim=0).T
            mod = torch.tanh(self.sample_mlp(standardize_features(feat)).squeeze(-1))
            eta_j = eta_base * (1.0 + 0.5 * mod)
        else:
            eta_j = eta_base * torch.ones(N, dtype=X.dtype)

        B1 = T + Lam1 / rho1
        W_new = update_W_pgd(W, B1, H, n_inner=20)

        B2_H = Z + Lam2 / rho2
        lhs = rho1 * (W_new.T @ W_new) + rho2 * torch.eye(r, dtype=X.dtype)
        rhs = rho1 * (W_new.T @ B1) + rho2 * B2_H
        H_new = torch.linalg.solve(lhs, rhs)

        A_mat = W_new @ H_new
        if self.loss == "fro":  T_new = (X + rho1 * A_mat - Lam1) / (rho1 + 1.0)
        elif self.loss == "l1":
            c = A_mat - Lam1 / rho1; diff = c - X
            T_new = X + torch.sign(diff) * torch.clamp(diff.abs() - 1.0 / rho1, min=0.0)
        elif self.loss == "kl": T_new = kl_t_update(X, A_mat, Lam1, rho1)
        else: raise ValueError(self.loss)

        B2_Z = H_new - Lam2 / rho2
        Z_new = z_subproblem(Z, B2_Z, rho2, eta_j, n_inner=30, penalty=self.penalty)

        Lam1_new = Lam1 + rho1 * (T_new - W_new @ H_new)
        Lam2_new = Lam2 + rho2 * (Z_new - H_new)

        if return_info:
            return (W_new, H_new, Z_new, T_new, Lam1_new, Lam2_new,
                    {'rho1': rho1.detach(), 'rho2': rho2.detach(),
                     'eta_j': eta_j.detach(), 'eta_base': eta_base.detach()})
        if return_eta_j:
            return W_new, H_new, Z_new, T_new, Lam1_new, Lam2_new, eta_j
        return W_new, H_new, Z_new, T_new, Lam1_new, Lam2_new

    def unroll(self, X, r, K_unroll=15, W0=None, H0=None,
               return_state=False, return_info=False):
        M, N = X.shape
        W = torch.rand(M, r, dtype=X.dtype) * 0.1 if W0 is None else W0.clone()
        H = torch.rand(r, N, dtype=X.dtype) * 0.1 if H0 is None else H0.clone()
        Z = H.clone(); T = W @ H
        Lam1 = torch.zeros(M, N, dtype=X.dtype)
        Lam2 = torch.zeros(r, N, dtype=X.dtype)
        info = None; eta_hist = []
        for k in range(K_unroll):
            if return_info:
                W, H, Z, T, Lam1, Lam2, info = self.forward_step(
                    X, W, H, Z, T, Lam1, Lam2, k, K_unroll, return_info=True)
                eta_hist.append(to_numpy(info['eta_j']))
            else:
                W, H, Z, T, Lam1, Lam2 = self.forward_step(
                    X, W, H, Z, T, Lam1, Lam2, k, K_unroll)
        if return_info:    return W, H, Z, T, Lam1, Lam2, info, eta_hist
        if return_state:   return W, H, Z, T, Lam1, Lam2
        return W, H, Z


# ============================================================
# 6. Synthetic data
# ============================================================

def generate_data(M=80, N=150, K=5, noise_std=0.1, outlier_frac=0.0,
                  imbalanced=False, seed=None):
    if seed is not None: torch.manual_seed(seed)
    if imbalanced:
        probs = torch.tensor([0.45, 0.25, 0.15, 0.10, 0.05])[:K]
        labels = torch.multinomial(probs / probs.sum(), N, replacement=True)
    else:
        labels = torch.randint(0, K, (N,))
    H_true = torch.zeros(K, N, dtype=dtype)
    H_true[labels, torch.arange(N)] = 1.0
    W_true = torch.rand(M, K, dtype=dtype) * 2.0
    X = W_true @ H_true + noise_std * torch.randn(M, N, dtype=dtype)
    if outlier_frac > 0:
        mask = torch.rand(M, N) < outlier_frac
        n = int(mask.sum().item())
        if n > 0: X[mask] += 5.0 * torch.randn(n, dtype=dtype)
    return X, W_true, H_true, labels


def generate_mixed(M=50, N=80, K=5, idx=0, seed=0):
    configs = [
        dict(noise_std=0.1, outlier_frac=0.0, imbalanced=False),
        dict(noise_std=0.3, outlier_frac=0.0, imbalanced=False),
        dict(noise_std=0.5, outlier_frac=0.05, imbalanced=False),
        dict(noise_std=0.2, outlier_frac=0.0, imbalanced=True),
        dict(noise_std=0.5, outlier_frac=0.05, imbalanced=True),
        dict(noise_std=1.0, outlier_frac=0.0, imbalanced=False),
    ]
    return generate_data(M, N, K, seed=seed, **configs[idx % len(configs)])


# ============================================================
# 7. Evaluation
# ============================================================

def evaluate(W, H, Z, labels, X, r, penalty="linear", loss="fro"):
    Z_eff = Z if Z is not None else H
    pred = Z_eff.argmax(dim=0).detach().cpu().numpy()
    ari = adjusted_rand_score(to_numpy(labels), pred)
    recon = compute_recon(X, W @ Z_eff, loss).item()
    orth = orth_penalty(Z_eff, penalty).item()
    gap = ((Z_eff - H) ** 2).sum().item() if Z is not None else 0.0
    return ari, recon, orth, gap


# ============================================================
# 8. Training
# ============================================================

def _train_learned(r, K_unroll, seed, use_sample=True, penalty="linear",
                   loss="fro", n_train=8, epochs=20, lr=1e-3, clip_norm=1.0,
                   mixed_train=False, verbose=False, data_override=None):
    if data_override is not None:
        train_X_raw = data_override
    elif mixed_train:
        train_X_raw = [generate_mixed(50, 80, r, idx=i, seed=1000 * seed + i)[0]
                       for i in range(n_train)]
    else:
        train_X_raw = [generate_data(50, 80, r, seed=1000 * seed + i)[0]
                       for i in range(n_train)]
    train_X = [prepare_data(X, loss)[0] for X in train_X_raw]

    base_losses = []
    with torch.no_grad():
        for X in train_X:
            Wb, Hb, Zb, *_ = admm_onmf(X, r, n_iters=K_unroll, loss=loss,
                                        penalty=penalty, init_eta=1.0,
                                        use_continuation=True)
            base_losses.append(compute_recon(X, Wb @ Zb, loss).item())

    model = LearnedADMM(r, feat_dim=3 * r + 2, use_sample=use_sample,
                        penalty=penalty, loss=loss).double()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for epoch in range(epochs):
        total = 0.0
        for idx, X in enumerate(train_X):
            W, H, Z = model.unroll(X, r, K_unroll=K_unroll)
            recon = compute_recon(X, W @ Z, loss)
            nop = normalized_orth(Z)
            pg = ((Z - H) ** 2).sum()
            loss_val = (recon / max(base_losses[idx], 1e-8)
                        + 0.5 * nop
                        + 0.1 * pg / (X.shape[1] * r))
            opt.zero_grad(); loss_val.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
            opt.step()
            total += loss_val.item()
        if verbose and epoch % 5 == 0:
            print(f"  epoch {epoch:2d}  loss={total/len(train_X):.4f}")
    return model


# ============================================================
# 9. Experiments
# ============================================================

def exp1_clean(penalty="linear"):
    print(f"\n[Exp 1] Clean synthetic (M=80, N=150, K=5)")
    X_raw, _, _, labels = generate_data(80, 150, 5, seed=0)
    X, scale = prepare_data(X_raw, "fro")
    print(f"  [prepare_data scale={scale:.3f}]")
    r = 5
    W0 = torch.rand(80, r, dtype=dtype) * 0.1
    H0 = torch.rand(r, 150, dtype=dtype) * 0.1
    for name, fn in [
        ("SNCP",     lambda: sncp_onmf(X, r, n_iters=300, penalty=penalty, W0=W0, H0=H0)),
        ("ADMM-Fro", lambda: admm_onmf(X, r, n_iters=300, loss="fro", penalty=penalty, W0=W0, H0=H0)),
    ]:
        t0 = time.time()
        with torch.no_grad(): out = fn()
        W, H = out[0], out[1]; Z = out[2] if len(out) > 3 else None
        ari, recon, orth, pg = evaluate(W, H, Z, labels, X, r, penalty)
        print(f"  {name:10s} ARI={ari:.3f}  recon={recon:.2f}  orth={orth:.4f}  "
              f"gap={pg:.2f}  time={time.time()-t0:.2f}s")


def exp2_outliers(penalty="linear"):
    print(f"\n[Exp 2] 5% outliers: Frobenius vs L1 in T-update")
    X_raw, _, _, labels = generate_data(80, 150, 5, outlier_frac=0.05, seed=1)
    r = 5
    W0 = torch.rand(80, r, dtype=dtype) * 0.1
    H0 = torch.rand(r, 150, dtype=dtype) * 0.1
    for loss in ["fro", "l1"]:
        X, scale = prepare_data(X_raw, loss)
        print(f"  [loss={loss}, prepare_data scale={scale:.3f}]")
        with torch.no_grad():
            W, H, Z, *_ = admm_onmf(X, r, n_iters=300, loss=loss, penalty=penalty,
                                     W0=W0, H0=H0)
        ari, recon, orth, pg = evaluate(W, H, Z, labels, X, r, penalty, loss)
        print(f"  ADMM-{loss:3s}  ARI={ari:.3f}  recon={recon:.2f}  orth={orth:.4f}  gap={pg:.2f}")


def exp3_compare(seed=0, penalty="linear", loss="fro", verbose=True):
    print(f"\n[Exp 3] Fixed vs Learned-Global vs Learned-Full (seed={seed})")
    r, K_unroll = 5, 15
    model_full = _train_learned(r, K_unroll, seed, True, penalty, loss, verbose=verbose)
    model_glob = _train_learned(r, K_unroll, seed, False, penalty, loss, verbose=False)
    X_test_raw, _, _, labels_test = generate_data(80, 150, r, seed=2000 + seed)
    X_test, _ = prepare_data(X_test_raw, loss)
    W0 = torch.rand(80, r, dtype=dtype) * 0.1
    H0 = torch.rand(r, 150, dtype=dtype) * 0.1
    rows = []
    with torch.no_grad():
        for name, mdl in [("Learned-Full", model_full), ("Learned-Global", model_glob)]:
            Wl, Hl, Zl = mdl.unroll(X_test, r, K_unroll=K_unroll, W0=W0, H0=H0)
            rows.append((name, *evaluate(Wl, Hl, Zl, labels_test, X_test, r, penalty, loss)))
        # Fixed(eta=X): genuinely constant eta=X (use_continuation=False)
        for eta_v in [0.1, 1.0, 10.0, 100.0]:
            Wf, Hf, Zf, *_ = admm_onmf(X_test, r, n_iters=K_unroll, loss=loss,
                                        penalty=penalty, W0=W0, H0=H0,
                                        init_eta=eta_v, use_continuation=False)
            rows.append((f"Fixed(eta={eta_v})",
                         *evaluate(Wf, Hf, Zf, labels_test, X_test, r, penalty, loss)))
    for name, ari, recon, orth, pg in rows:
        print(f"  {name:22s} ARI={ari:.3f}  recon={recon:.2f}  orth={orth:.4f}  gap={pg:.2f}")
    return model_full, model_glob, X_test, labels_test, W0, H0


def exp4_hard_data(seed=0, penalty="linear", loss="l1"):
    print(f"\n[Exp 4] Hard: 5% outliers + imbalanced + noisy (loss={loss})")
    r, K_unroll = 5, 15
    X_raw, _, _, labels = generate_data(80, 150, r, noise_std=0.5,
                                         outlier_frac=0.05, imbalanced=True, seed=3000 + seed)
    X, _ = prepare_data(X_raw, loss)
    W0 = torch.rand(80, r, dtype=dtype) * 0.1
    H0 = torch.rand(r, 150, dtype=dtype) * 0.1
    mf = _train_learned(r, K_unroll, seed, True, penalty, loss, mixed_train=True, n_train=24)
    mg = _train_learned(r, K_unroll, seed, False, penalty, loss, mixed_train=True, n_train=24)
    rows = []
    with torch.no_grad():
        for name, mdl in [("Learned-Full", mf), ("Learned-Global", mg)]:
            Wl, Hl, Zl, _, _, _, info, _ = mdl.unroll(X, r, K_unroll=K_unroll,
                                                       W0=W0, H0=H0, return_info=True)
            eta_last = info['eta_j'].detach()
            cov = (eta_last.std() / (eta_last.mean() + 1e-8)).item()
            rows.append((name, *evaluate(Wl, Hl, Zl, labels, X, r, penalty, loss),
                         cov, info['rho2'].item()))
        for eta_v in [1.0, 10.0, 100.0]:
            Wf, Hf, Zf, *_ = admm_onmf(X, r, n_iters=K_unroll, loss=loss, penalty=penalty,
                                        W0=W0, H0=H0, init_eta=eta_v, use_continuation=False)
            rows.append((f"Fixed(eta={eta_v})",
                         *evaluate(Wf, Hf, Zf, labels, X, r, penalty, loss),
                         float('nan'), float('nan')))
    for name, ari, recon, orth, pg, cov, rho2_v in rows:
        cov_s = f"CoV={cov:.3f}" if not np.isnan(cov) else ""
        rho_s = f"rho2={rho2_v:.2f}" if not np.isnan(rho2_v) else ""
        print(f"  {name:20s} ARI={ari:.3f}  recon={recon:.2f}  orth={orth:.4f}  "
              f"gap={pg:.2f}  {cov_s}  {rho_s}")


def exp5_multiseed(n_seeds=3, penalty="linear", loss="fro"):
    print(f"\n[Exp 5] Multi-seed ({n_seeds} seeds, n_train=24)")
    r, K_unroll = 5, 15
    full_s, glob_s, fixed_s = [], [], []
    for s in range(n_seeds):
        X_raw, _, _, labels = generate_data(80, 150, r, seed=4000 + s)
        X, _ = prepare_data(X_raw, loss)
        W0 = torch.rand(80, r, dtype=dtype) * 0.1
        H0 = torch.rand(r, 150, dtype=dtype) * 0.1
        mf = _train_learned(r, K_unroll, s, True, penalty, loss, n_train=24)
        mg = _train_learned(r, K_unroll, s, False, penalty, loss, n_train=24)
        with torch.no_grad():
            Wl, Hl, Zl = mf.unroll(X, r, K_unroll=K_unroll, W0=W0, H0=H0)
            Wg, Hg, Zg = mg.unroll(X, r, K_unroll=K_unroll, W0=W0, H0=H0)
            Wf, Hf, Zf, *_ = admm_onmf(X, r, n_iters=K_unroll, loss=loss, penalty=penalty,
                                        W0=W0, H0=H0, init_eta=1.0, use_continuation=True)
        full_s.append(evaluate(Wl, Hl, Zl, labels, X, r, penalty, loss))
        glob_s.append(evaluate(Wg, Hg, Zg, labels, X, r, penalty, loss))
        fixed_s.append(evaluate(Wf, Hf, Zf, labels, X, r, penalty, loss))
    for name, arr in [("Learned-Full", full_s), ("Learned-Global", glob_s), ("Fixed@15", fixed_s)]:
        a = np.array(arr)
        print(f"  {name:16s} ARI={a[:,0].mean():.3f}±{a[:,0].std():.3f}  "
              f"recon={a[:,1].mean():.1f}±{a[:,1].std():.1f}  "
              f"orth={a[:,2].mean():.4f}±{a[:,2].std():.4f}")


# ---- digits ----

def _load_digits(loss="fro"):
    from sklearn.datasets import load_digits
    data = load_digits()
    X = torch.tensor(data.data.T.astype(np.float64), dtype=dtype)
    if loss == "kl": X = X.clamp(min=1e-4)
    labels = torch.tensor(data.target, dtype=torch.long)
    X, scale = prepare_data(X, loss)
    return X, labels, scale


def exp_digits(seed=0, loss="fro", exp_label="Exp 6"):
    print(f"\n[{exp_label}] Digits (loss={loss}, all on same X_test)")
    X, labels, scale = _load_digits(loss=loss)
    print(f"  [prepare_data scale={scale:.3f}]")
    r, K_unroll = 10, 15
    X_train = X[:, :1200]; X_test = X[:, 1200:]
    labels_test = labels[1200:]
    X_norm = X_test.norm().item(); N_test = X_test.shape[1]
    W0 = torch.rand(64, r, dtype=dtype) * 0.1
    H0 = torch.rand(r, N_test, dtype=dtype) * 0.1

    def rel(W, Z): return ((X_test - W @ Z).norm() / X_norm).item()

    with torch.no_grad():
        t0 = time.time()
        Ws, Hs, _ = sncp_onmf(X_test, r, n_iters=K_unroll, penalty="linear", W0=W0, H0=H0)
        ari, _, orth, _ = evaluate(Ws, Hs, Hs, labels_test, X_test, r, "linear", loss)
        print(f"  SNCP@15                 ARI={ari:.3f}  rel_recon={rel(Ws, Hs):.4f}  "
              f"orth={orth:.4f}  time={time.time()-t0:.2f}s")

        # Fixed@15 (eta=X): genuinely constant eta=X
        for eta_v in [0.1, 1.0, 10.0, 100.0]:
            t0 = time.time()
            Wf, Hf, Zf, *_ = admm_onmf(X_test, r, n_iters=K_unroll, loss=loss,
                                        penalty="linear", W0=W0, H0=H0,
                                        init_eta=eta_v, use_continuation=False)
            ari, _, orth, _ = evaluate(Wf, Hf, Zf, labels_test, X_test, r, "linear", loss)
            print(f"  Fixed@15 const(eta={eta_v:<4}) ARI={ari:.3f}  "
                  f"rel_recon={rel(Wf, Zf):.4f}  orth={orth:.4f}  "
                  f"time={time.time()-t0:.2f}s")

        # Fixed@100 with continuation to 500 (proper adaptive baseline)
        t0 = time.time()
        Wfc, Hfc, Zfc, *_ = admm_onmf(X_test, r, n_iters=100, loss=loss,
                                       penalty="linear", W0=W0, H0=H0,
                                       init_eta=1.0, use_continuation=True,
                                       eta_growth=1.05, eta_max=500.0)
        ari, _, orth, _ = evaluate(Wfc, Hfc, Zfc, labels_test, X_test, r, "linear", loss)
        print(f"  Fixed@100 cont-to-500   ARI={ari:.3f}  "
              f"rel_recon={rel(Wfc, Zfc):.4f}  orth={orth:.4f}  "
              f"time={time.time()-t0:.2f}s")

    # 0-shot (trained on synthetic)
    model_zs = _train_learned(r, K_unroll, seed, False, "linear", loss, n_train=8)
    with torch.no_grad():
        t0 = time.time()
        Wl, Hl, Zl = model_zs.unroll(X_test, r, K_unroll=K_unroll, W0=W0, H0=H0)
        ari, _, orth, _ = evaluate(Wl, Hl, Zl, labels_test, X_test, r, "linear", loss)
        print(f"  Learned-Global 0-shot   ARI={ari:.3f}  rel_recon={rel(Wl, Zl):.4f}  "
              f"orth={orth:.4f}  time={time.time()-t0:.2f}s")

    # in-domain
    train_mats = [X_train[:, torch.randint(0, 1200, (80,))] for _ in range(8)]
    model_id = _train_learned(r, K_unroll, seed, False, "linear", loss, data_override=train_mats)
    with torch.no_grad():
        t0 = time.time()
        Wi, Hi, Zi = model_id.unroll(X_test, r, K_unroll=K_unroll, W0=W0, H0=H0)
        ari, _, orth, _ = evaluate(Wi, Hi, Zi, labels_test, X_test, r, "linear", loss)
        print(f"  Learned-Global in-dom   ARI={ari:.3f}  rel_recon={rel(Wi, Zi):.4f}  "
              f"orth={orth:.4f}  time={time.time()-t0:.2f}s")


def exp9_digits_kl(seed=0):
    exp_digits(seed=seed, loss="kl", exp_label="Exp 9")


def exp7_modularity_kl():
    print("\n[Exp 7] Modularity: KL loss on synthetic nonnegative data")
    X_raw, _, _, labels = generate_data(80, 150, 5, seed=2)
    X_raw = X_raw.clamp(min=1e-4)
    X, scale = prepare_data(X_raw, "kl")
    print(f"  [prepare_data scale={scale:.3f}]")
    r = 5
    with torch.no_grad():
        Wf, Hf, Zf, *_ = admm_onmf(X, r, n_iters=100, loss="kl",
                                     penalty="linear", init_eta=1.0,
                                     use_continuation=True, eta_max=500.0)
        ari_f, recon_f, orth_f, pg_f = evaluate(Wf, Hf, Zf, labels, X, r, "linear", "kl")
    print(f"  Fixed KL (100 iters) ARI={ari_f:.3f}  recon={recon_f:.2f}  "
          f"orth={orth_f:.4f}  gap={pg_f:.2f}")
    model = _train_learned(r, 15, seed=0, use_sample=True, penalty="linear",
                            loss="kl", n_train=8, epochs=15)
    with torch.no_grad():
        Wl, Hl, Zl = model.unroll(X, r, K_unroll=15)
        ari_l, recon_l, orth_l, pg_l = evaluate(Wl, Hl, Zl, labels, X, r, "linear", "kl")
    print(f"  Learned KL (15 iters) ARI={ari_l:.3f}  recon={recon_l:.2f}  "
          f"orth={orth_l:.4f}  gap={pg_l:.2f}")


# ---- NEW exp 8: continuation during refinement ----

def exp8_convergence_curves(seed=0, K_total=100, K_unroll=15, loss="fro",
                             eta_max_refine=500.0, eta_growth_refine=1.05):
    print(f"\n[Exp 8] Convergence curves on digits X_test "
          f"(K={K_total}, unroll={K_unroll}, loss={loss})")
    print(f"  refinement continuation: eta_growth={eta_growth_refine}, "
          f"eta_max={eta_max_refine}")
    X, labels, _ = _load_digits(loss=loss)
    r = 10
    X_test = X[:, 1200:]; labels_test = labels[1200:]
    X_norm = X_test.norm().item()
    W0 = torch.rand(64, r, dtype=dtype) * 0.1
    H0 = torch.rand(r, 597, dtype=dtype) * 0.1

    rows = []  # method, k, ari, rel_recon, orth, eta
    with torch.no_grad():
        _, _, _, traj = sncp_onmf(X_test, r, n_iters=K_total, penalty="linear",
                                   W0=W0, H0=H0,
                                   track_ari=labels_test, track_every=1, return_traj=True)
    for k, ari, rel, orth in traj:
        rows.append(("SNCP", k + 1, ari, rel, orth, float('nan')))

    # Fixed_eta1_const: genuinely constant eta=1
    with torch.no_grad():
        _, _, _, _, _, _, _, traj = admm_onmf(
            X_test, r, n_iters=K_total, loss=loss, penalty="linear",
            init_eta=1.0, use_continuation=False, W0=W0, H0=H0,
            track_ari=labels_test, track_every=1, return_traj=True)
    for k, ari, rel, orth, eta in traj:
        rows.append(("Fixed_eta1_const", k + 1, ari, rel, orth, eta))

    # Fixed_eta100_const: genuinely constant eta=100
    with torch.no_grad():
        _, _, _, _, _, _, _, traj = admm_onmf(
            X_test, r, n_iters=K_total, loss=loss, penalty="linear",
            init_eta=100.0, use_continuation=False, W0=W0, H0=H0,
            track_ari=labels_test, track_every=1, return_traj=True)
    for k, ari, rel, orth, eta in traj:
        rows.append(("Fixed_eta100_const", k + 1, ari, rel, orth, eta))

    # Fixed_cont_to_500: continuation from 1 → 500
    with torch.no_grad():
        _, _, _, _, _, _, _, traj = admm_onmf(
            X_test, r, n_iters=K_total, loss=loss, penalty="linear",
            init_eta=1.0, use_continuation=True,
            eta_growth=eta_growth_refine, eta_max=eta_max_refine,
            W0=W0, H0=H0,
            track_ari=labels_test, track_every=1, return_traj=True)
    for k, ari, rel, orth, eta in traj:
        rows.append(("Fixed_cont_500", k + 1, ari, rel, orth, eta))

    # Learned-Global: 15 learned + 85 with CONTINUATION
    model = _train_learned(r, K_unroll, seed, False, "linear", loss, n_train=8)
    with torch.no_grad():
        W, H, Z, T = W0.clone(), H0.clone(), H0.clone(), W0 @ H0
        Lam1 = torch.zeros(64, 597, dtype=dtype)
        Lam2 = torch.zeros(r, 597, dtype=dtype)
        info = None
        for k in range(K_unroll):
            W, H, Z, T, Lam1, Lam2, info = model.forward_step(
                X_test, W, H, Z, T, Lam1, Lam2, k, K_unroll, return_info=True)
            pred = Z.argmax(dim=0).detach().cpu().numpy()
            ari = adjusted_rand_score(to_numpy(labels_test), pred)
            rel = ((X_test - W @ Z).norm() / X_norm).item()
            orth = orth_penalty(Z, "linear").item()
            eta_val = info['eta_base'].item()
            rows.append(("Learned-Global", k + 1, ari, rel, orth, eta_val))

        rho1_f = info['rho1'].item(); rho2_f = info['rho2'].item()
        eta_f = info['eta_base'].item()
        # CONTINUATION enabled during refinement
        _, _, _, _, _, _, _, traj_f = admm_onmf(
            X_test, r, n_iters=K_total - K_unroll, loss=loss, penalty="linear",
            rho1=rho1_f, rho2=rho2_f,
            W0=W, H0=H, Z0=Z, T0=T, Lam1_0=Lam1, Lam2_0=Lam2,
            init_eta=eta_f, use_continuation=True,
            eta_growth=eta_growth_refine, eta_max=eta_max_refine,
            adapt_rho2=True,
            track_ari=labels_test, track_every=1, return_traj=True)
    for k, ari, rel, orth, eta in traj_f:
        rows.append(("Learned-Global", k + K_unroll + 1, ari, rel, orth, eta))

    # Save CSV
    with open("convergence_curves.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "k", "ari", "recon_rel", "orth", "eta"])
        w.writerows(rows)
    print(f"  Wrote {len(rows)} rows to convergence_curves.csv")

    print("  Checkpoint summary (ARI / rel_recon / eta):")
    for m in ["SNCP", "Fixed_eta1_const", "Fixed_eta100_const",
              "Fixed_cont_500", "Learned-Global"]:
        pts = []
        for kc in [1, 5, 15, 30, 50, 100]:
            hits = [x for x in rows if x[0] == m and x[1] == kc]
            if hits:
                _, _, ari, rel, orth, eta = hits[0]
                eta_s = f"/eta={eta:.0f}" if not np.isnan(eta) else ""
                pts.append(f"k={kc}:ARI={ari:.3f}/rel={rel:.3f}{eta_s}")
        print(f"    {m:20s} " + "  ".join(pts))


if __name__ == "__main__":
    PENALTY = "linear"
    exp1_clean(penalty=PENALTY)
    exp2_outliers(penalty=PENALTY)
    exp3_compare(seed=0, penalty=PENALTY, loss="fro", verbose=True)
    exp4_hard_data(seed=0, penalty=PENALTY, loss="l1")
    exp5_multiseed(n_seeds=3, penalty=PENALTY, loss="fro")
    exp_digits(seed=0, loss="fro", exp_label="Exp 6")
    exp9_digits_kl(seed=0)
    exp7_modularity_kl()
    exp8_convergence_curves(seed=0, K_total=100, K_unroll=15, loss="fro")