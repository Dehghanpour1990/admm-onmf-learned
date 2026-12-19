"""
paper_benchmarksv4.py — multi-seed benchmarks with:
  - equal-budget K=15 / K=50 comparisons
  - full ± std for every metric
  - d_min(Z) = min_i ||z^(i)||_2 column
  - 4-parameter open-loop baseline (from openloop_baseline.py)

Requires: validate_admm_onmfv13.py, openloop_baseline.py.

Produces:
  paper_tables.md
  convergence_curves.png (via v13 CSV if exists)
"""
import time
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from scipy.optimize import linear_sum_assignment

from validate_admm_onmfv13 import (
    prepare_data, admm_onmf, sncp_onmf, LearnedADMM, _train_learned,
    evaluate, compute_recon, to_numpy, dtype, generate_data,
    orth_penalty, normalized_orth, kl_div_elementwise,
)
from openloop_baseline import fit_openloop, run_openloop

torch.manual_seed(42)
np.random.seed(42)


# ============================================================
# Config
# ============================================================
CONFIG = {
    "digits_test_seeds": 10,
    "poisson_test_seeds": 10,
    "olivetti_test_seeds": 5,
    "newsgroups_test_seeds": 5,
    "run_digits": True,
    "run_poisson": True,
    "run_olivetti": True,
    "run_newsgroups": True,
    "olivetti_K": 10,
    "newsgroups_K": 5,
    "newsgroups_max_features": 2000,
    "newsgroups_max_docs": 2000,
    "fit_openloop": True,           # set False to skip open-loop baseline
}


# ============================================================
# Clustering metrics (unchanged from v3)
# ============================================================
def clustering_acc(y_pred, y_true):
    y_pred = to_numpy(y_pred).astype(np.int64)
    y_true = to_numpy(y_true).astype(np.int64)
    _, yp = np.unique(y_pred, return_inverse=True)
    _, yt = np.unique(y_true, return_inverse=True)
    W = np.zeros((yp.max() + 1, yt.max() + 1), dtype=np.int64)
    np.add.at(W, (yp, yt), 1)
    row, col = linear_sum_assignment(-W)
    return W[row, col].sum() / len(y_true)


def purity_score(y_pred, y_true):
    y_pred = to_numpy(y_pred); y_true = to_numpy(y_true)
    total = 0
    for c in np.unique(y_pred):
        mask = y_pred == c
        if mask.sum() > 0:
            _, counts = np.unique(y_true[mask], return_counts=True)
            total += counts.max()
    return total / len(y_true)


def nmi_score(y_pred, y_true):
    return float(normalized_mutual_info_score(to_numpy(y_true),
                                               to_numpy(y_pred)))


def normalized_orthogonality(Z, r):
    Z_np = to_numpy(Z)
    row_norms = np.linalg.norm(Z_np, axis=1, keepdims=True) + 1e-12
    Q = Z_np / row_norms
    return float(np.linalg.norm(Q @ Q.T - np.eye(r), 'fro') / (r ** 2))


def d_min_row_norm(Z):
    """min_i ||z^(i)||_2 — proxy for 'no collapsed clusters' (exact ONMF → 1)."""
    return Z.norm(dim=1).min().item()


# ============================================================
# Multi-seed runner (adds d_min)
# ============================================================
def multiseed_eval(X, labels, r, methods, n_seeds, loss="fro", penalty="linear"):
    X_norm = X.norm().item()
    results = {name: {"ari": [], "acc": [], "nmi": [], "purity": [],
                       "recon": [], "orth": [], "norm_orth": [],
                       "d_min": [], "time": []}
               for name in methods}
    for s in range(n_seeds):
        W0 = torch.rand(X.shape[0], r, dtype=dtype) * 0.1
        H0 = torch.rand(r, X.shape[1], dtype=dtype) * 0.1
        for name, fn in methods.items():
            t0 = time.time()
            with torch.no_grad():
                out = fn(W0.clone(), H0.clone())
            elapsed = time.time() - t0
            W, H = out[0], out[1]
            Z = out[2] if len(out) >= 3 and isinstance(out[2], torch.Tensor) else None
            Z_eff = Z if Z is not None else H
            pred = Z_eff.argmax(dim=0).detach().cpu().numpy()
            results[name]["ari"].append(adjusted_rand_score(to_numpy(labels), pred))
            results[name]["acc"].append(clustering_acc(pred, labels))
            results[name]["nmi"].append(nmi_score(pred, labels))
            results[name]["purity"].append(purity_score(pred, labels))
            if loss == "fro":
                recon = ((X - W @ Z_eff).norm() / X_norm).item()
            elif loss == "l1":
                recon = (X - W @ Z_eff).abs().sum().item() / X.abs().sum().item()
            elif loss == "kl":
                recon = kl_div_elementwise(X, W @ Z_eff).sum().item()
            results[name]["recon"].append(recon)
            results[name]["orth"].append(orth_penalty(Z_eff, penalty).item())
            results[name]["norm_orth"].append(normalized_orthogonality(Z_eff, r))
            results[name]["d_min"].append(d_min_row_norm(Z_eff))
            results[name]["time"].append(elapsed)
    return results


def summarize(results):
    return {name: {k: (np.mean(v[k]), np.std(v[k])) for k in v}
            for name, v in results.items()}


def format_table(summary, title, dataset, K, loss="fro"):
    """Full markdown table with mean ± std for every metric + d_min column."""
    header = ("| Method | ARI | ACC | NMI | Purity | "
              + ("Rel. recon |" if loss in ("fro", "l1") else "KL |")
              + " N-Orth | d_min | Time (s) |")
    lines = [f"### {title}", "",
             f"Dataset: {dataset}, K={K}, loss={loss}", "",
             header, "|---|---|---|---|---|---|---|---|---|---|"]
    for name, v in summary.items():
        def m(x): return f"{x[0]:.3f}±{x[1]:.3f}"
        lines.append(
            f"| {name} | {m(v['ari'])} | {m(v['acc'])} | {m(v['nmi'])} | "
            f"{m(v['purity'])} | {m(v['recon'])} | {m(v['norm_orth'])} | "
            f"{m(v['d_min'])} | {v['time'][0]:.3f} |")
    lines.append("")
    return "\n".join(lines)


# ============================================================
# Refinement helper (unchanged)
# ============================================================
def _learned_then_refine(X, r, model, W0, H0, loss="fro", penalty="linear",
                          K_unroll=15, K_refine=35,
                          eta_growth=1.05, eta_max=500.0):
    with torch.no_grad():
        W, H, Z, T, Lam1, Lam2, info, _ = model.unroll(
            X, r, K_unroll=K_unroll, W0=W0, H0=H0, return_info=True)
        W2, H2, Z2, *_ = admm_onmf(
            X, r, n_iters=K_refine, loss=loss, penalty=penalty,
            rho1=info['rho1'].item(), rho2=info['rho2'].item(),
            W0=W, H0=H, Z0=Z, T0=T,
            Lam1_0=Lam1, Lam2_0=Lam2,
            init_eta=info['eta_base'].item(),
            use_continuation=True,
            eta_growth=eta_growth, eta_max=eta_max,
            adapt_rho2=True)
    return W2, H2, Z2


# ============================================================
# Datasets (unchanged from v3)
# ============================================================
def load_digits_data(loss="fro"):
    from sklearn.datasets import load_digits
    data = load_digits()
    X = torch.tensor(data.data.T.astype(np.float64), dtype=dtype)
    if loss == "kl": X = X.clamp(min=1e-4)
    labels = torch.tensor(data.target, dtype=torch.long)
    X, _ = prepare_data(X, loss)
    return X, labels


def load_olivetti_data(loss="fro"):
    from sklearn.datasets import fetch_olivetti_faces
    data = fetch_olivetti_faces()
    X_np = data.images.reshape(400, -1).T
    X = torch.tensor(X_np, dtype=dtype)
    if loss == "kl": X = X.clamp(min=1e-4)
    labels = torch.tensor(data.target, dtype=torch.long)
    X, _ = prepare_data(X, loss)
    return X, labels


def load_20newsgroups_data(K=5, max_features=2000, max_docs=2000, loss="kl"):
    from sklearn.datasets import fetch_20newsgroups
    from sklearn.feature_extraction.text import CountVectorizer
    all_cats = ['alt.atheism', 'comp.graphics', 'rec.sport.baseball',
                'sci.med', 'talk.religion.misc', 'comp.sys.ibm.pc.hardware',
                'misc.forsale', 'rec.autos', 'sci.space',
                'soc.religion.christian']
    cats = all_cats[:K]
    print(f"  Loading 20newsgroups ({K} cats: {cats})...")
    data = fetch_20newsgroups(subset='train', categories=cats,
                              remove=('headers', 'footers', 'quotes'))
    vec = CountVectorizer(max_features=max_features, min_df=5,
                          stop_words='english')
    X_sp = vec.fit_transform(data.data)
    if X_sp.shape[0] > max_docs:
        idx = np.random.RandomState(42).choice(
            X_sp.shape[0], max_docs, replace=False)
        X_sp = X_sp[idx]
        labels = np.array(data.target)[idx]
    else:
        labels = np.array(data.target)
    X = torch.tensor(X_sp.toarray().T.astype(np.float64), dtype=dtype)
    labels = torch.tensor(labels, dtype=torch.long)
    X, _ = prepare_data(X, loss)
    return X, labels


def generate_poisson_data(M=80, N=150, K=5, seed=0):
    torch.manual_seed(seed)
    labels = torch.randint(0, K, (N,))
    H_true = torch.zeros(K, N, dtype=dtype)
    H_true[labels, torch.arange(N)] = 1.0
    W_true = torch.rand(M, K, dtype=dtype) * 5.0
    rate = W_true @ H_true
    X = torch.poisson(rate).to(dtype)
    return X, W_true, H_true, labels


# ============================================================
# Convergence plot (unchanged from v3)
# ============================================================
def plot_convergence(csv_path="convergence_curves.csv",
                     out_path="convergence_curves.png"):
    if not Path(csv_path).exists():
        print(f"  {csv_path} not found, skipping plot.")
        return
    import pandas as pd
    import matplotlib.pyplot as plt
    df = pd.read_csv(csv_path)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for m in df.method.unique():
        sub = df[df.method == m]
        axes[0].plot(sub.k, sub.ari, label=m, marker='.', markersize=3)
        axes[1].plot(sub.k, sub.recon_rel, label=m, marker='.', markersize=3)
        axes[2].plot(sub.k, sub.orth, label=m, marker='.', markersize=3)
    axes[0].set_xlabel("k"); axes[0].set_ylabel("ARI")
    axes[1].set_xlabel("k"); axes[1].set_ylabel("Rel. recon")
    axes[2].set_xlabel("k"); axes[2].set_ylabel("Orth. penalty")
    axes[0].legend(fontsize=7)
    for ax in axes: ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  Saved {out_path}")


# ============================================================
# Main
# ============================================================
def main():
    tables = []

    # ----------------------------------------------------------
    # Table 1: Digits (fro), 10 test seeds
    # ----------------------------------------------------------
    if CONFIG["run_digits"]:
        print("\n" + "=" * 70)
        print("Table 1: Digits (fro, K=15 & K=50, 10 seeds)")
        print("=" * 70)
        X, labels = load_digits_data(loss="fro")
        r = 10
        X_train = X[:, :1200]; X_test = X[:, 1200:]
        labels_test = labels[1200:]

        train_mats = [X_train[:, torch.randint(0, 1200, (80,))] for _ in range(8)]
        model_id = _train_learned(r, 15, seed=0, use_sample=False,
                                   penalty="linear", loss="fro",
                                   data_override=train_mats)
        model_zs = _train_learned(r, 15, seed=0, use_sample=False,
                                   penalty="linear", loss="fro", n_train=8)

        methods = {
            "SNCP@15": lambda W0, H0: sncp_onmf(
                X_test, r, n_iters=15, penalty="linear", W0=W0, H0=H0),
            "Fixed_eta1_const": lambda W0, H0: admm_onmf(
                X_test, r, n_iters=15, loss="fro", penalty="linear",
                W0=W0, H0=H0, init_eta=1.0, use_continuation=False)[:3],
            "Fixed_eta10_const": lambda W0, H0: admm_onmf(
                X_test, r, n_iters=15, loss="fro", penalty="linear",
                W0=W0, H0=H0, init_eta=10.0, use_continuation=False)[:3],
            "Fixed_eta100_const": lambda W0, H0: admm_onmf(
                X_test, r, n_iters=15, loss="fro", penalty="linear",
                W0=W0, H0=H0, init_eta=100.0, use_continuation=False)[:3],
            "Learned-Global 0shot": lambda W0, H0: model_zs.unroll(
                X_test, r, K_unroll=15, W0=W0, H0=H0),
            "Learned-Global in-dom": lambda W0, H0: model_id.unroll(
                X_test, r, K_unroll=15, W0=W0, H0=H0),
            "SNCP@50": lambda W0, H0: sncp_onmf(
                X_test, r, n_iters=50, penalty="linear", W0=W0, H0=H0),
            "Fixed@50 (cont)": lambda W0, H0: admm_onmf(
                X_test, r, n_iters=50, loss="fro", penalty="linear",
                W0=W0, H0=H0, init_eta=1.0, use_continuation=True,
                eta_growth=1.05, eta_max=500.0)[:3],
            "Learned-Global (15+35 cont)": lambda W0, H0: _learned_then_refine(
                X_test, r, model_id, W0, H0, loss="fro"),
        }

        # --- Open-loop baseline ---
        if CONFIG["fit_openloop"]:
            print("  Fitting open-loop schedule (grid search)...")
            t0 = time.time()
            ol_params = fit_openloop(train_mats, r, K=15, loss="fro",
                                      verbose=False)
            print(f"  Open-loop fit: params={ol_params} "
                  f"({time.time()-t0:.1f}s)")
            methods["Openloop@15"] = lambda W0, H0: run_openloop(
                X_test, r, ol_params, 15, loss="fro", W0=W0, H0=H0)
            methods["Openloop@50"] = lambda W0, H0: run_openloop(
                X_test, r, ol_params, 50, loss="fro", W0=W0, H0=H0)

        res = multiseed_eval(X_test, labels_test, r, methods,
                              n_seeds=CONFIG["digits_test_seeds"], loss="fro")
        summary = summarize(res)
        tables.append(format_table(summary, "Digits (Frobenius)",
                                     "sklearn digits 64x597 test", K=15))
        for name, v in summary.items():
            print(f"  {name:30s} ARI={v['ari'][0]:.3f}±{v['ari'][1]:.3f}  "
                  f"ACC={v['acc'][0]:.3f}  NMI={v['nmi'][0]:.3f}  "
                  f"rel={v['recon'][0]:.3f}  "
                  f"N-Orth={v['norm_orth'][0]:.3f}  "
                  f"d_min={v['d_min'][0]:.3f}")

    # ----------------------------------------------------------
    # Table 2: Poisson synthetic (KL), 10 test seeds
    # ----------------------------------------------------------
    if CONFIG["run_poisson"]:
        print("\n" + "=" * 70)
        print("Table 2: Poisson synthetic (KL, K=15 & K=50, 10 seeds)")
        print("=" * 70)
        X, _, _, labels = generate_poisson_data(80, 150, 5, seed=0)
        X, _ = prepare_data(X, "kl")
        r = 5

        train_mats = []
        for i in range(8):
            Xt, _, _, _ = generate_poisson_data(50, 80, r, seed=100 + i)
            Xt, _ = prepare_data(Xt, "kl")
            train_mats.append(Xt)
        model_kl = _train_learned(r, 15, seed=0, use_sample=False,
                                   penalty="linear", loss="kl",
                                   data_override=train_mats)

        methods = {
            "Fixed_eta1_const (KL)": lambda W0, H0: admm_onmf(
                X, r, n_iters=15, loss="kl", penalty="linear",
                W0=W0, H0=H0, init_eta=1.0, use_continuation=False)[:3],
            "Fixed_eta10_const (KL)": lambda W0, H0: admm_onmf(
                X, r, n_iters=15, loss="kl", penalty="linear",
                W0=W0, H0=H0, init_eta=10.0, use_continuation=False)[:3],
            "Learned-Global in-dom (KL)": lambda W0, H0: model_kl.unroll(
                X, r, K_unroll=15, W0=W0, H0=H0),
            "Fixed@50 (cont, KL)": lambda W0, H0: admm_onmf(
                X, r, n_iters=50, loss="kl", penalty="linear",
                W0=W0, H0=H0, init_eta=1.0, use_continuation=True,
                eta_growth=1.05, eta_max=500.0)[:3],
            "Learned-Global (15+35 cont, KL)": lambda W0, H0: _learned_then_refine(
                X, r, model_kl, W0, H0, loss="kl"),
        }

        if CONFIG["fit_openloop"]:
            print("  Fitting open-loop schedule (grid search)...")
            t0 = time.time()
            ol_params = fit_openloop(train_mats, r, K=15, loss="kl",
                                      verbose=False)
            print(f"  Open-loop fit: params={ol_params} "
                  f"({time.time()-t0:.1f}s)")
            methods["Openloop@15 (KL)"] = lambda W0, H0: run_openloop(
                X, r, ol_params, 15, loss="kl", W0=W0, H0=H0)
            methods["Openloop@50 (KL)"] = lambda W0, H0: run_openloop(
                X, r, ol_params, 50, loss="kl", W0=W0, H0=H0)

        res = multiseed_eval(X, labels, r, methods,
                              n_seeds=CONFIG["poisson_test_seeds"], loss="kl")
        summary = summarize(res)
        tables.append(format_table(summary, "Poisson Synthetic (KL)",
                                     "M=80 N=150 K=5 Poisson counts", K=15,
                                     loss="kl"))
        for name, v in summary.items():
            print(f"  {name:34s} ARI={v['ari'][0]:.3f}±{v['ari'][1]:.3f}  "
                  f"ACC={v['acc'][0]:.3f}  NMI={v['nmi'][0]:.3f}  "
                  f"KL={v['recon'][0]:.2f}  "
                  f"N-Orth={v['norm_orth'][0]:.3f}  "
                  f"d_min={v['d_min'][0]:.3f}")

    # ----------------------------------------------------------
    # Table 3: Olivetti (fro), 5 test seeds
    # ----------------------------------------------------------
    if CONFIG["run_olivetti"]:
        print("\n" + "=" * 70)
        print("Table 3: Olivetti (fro, K=15 & K=50, 5 seeds)")
        print("=" * 70)
        X, labels = load_olivetti_data(loss="fro")
        r = CONFIG["olivetti_K"]
        X_train = X[:, :300]; X_test = X[:, 300:]
        labels_test = labels[300:]

        train_mats = [X_train[:, torch.randint(0, 300, (80,))] for _ in range(8)]
        model_ol = _train_learned(r, 15, seed=0, use_sample=False,
                                   penalty="linear", loss="fro",
                                   data_override=train_mats)
        model_ol_zs = _train_learned(r, 15, seed=0, use_sample=False,
                                      penalty="linear", loss="fro", n_train=8)

        methods = {
            "SNCP@15": lambda W0, H0: sncp_onmf(
                X_test, r, n_iters=15, penalty="linear", W0=W0, H0=H0),
            "Fixed_eta1_const": lambda W0, H0: admm_onmf(
                X_test, r, n_iters=15, loss="fro", penalty="linear",
                W0=W0, H0=H0, init_eta=1.0, use_continuation=False)[:3],
            "Fixed_eta10_const": lambda W0, H0: admm_onmf(
                X_test, r, n_iters=15, loss="fro", penalty="linear",
                W0=W0, H0=H0, init_eta=10.0, use_continuation=False)[:3],
            "Learned-Global 0shot": lambda W0, H0: model_ol_zs.unroll(
                X_test, r, K_unroll=15, W0=W0, H0=H0),
            "Learned-Global in-dom": lambda W0, H0: model_ol.unroll(
                X_test, r, K_unroll=15, W0=W0, H0=H0),
            "SNCP@50": lambda W0, H0: sncp_onmf(
                X_test, r, n_iters=50, penalty="linear", W0=W0, H0=H0),
            "Fixed@50 (cont)": lambda W0, H0: admm_onmf(
                X_test, r, n_iters=50, loss="fro", penalty="linear",
                W0=W0, H0=H0, init_eta=1.0, use_continuation=True,
                eta_growth=1.05, eta_max=500.0)[:3],
            "Learned-Global (15+35 cont)": lambda W0, H0: _learned_then_refine(
                X_test, r, model_ol, W0, H0, loss="fro"),
        }

        if CONFIG["fit_openloop"]:
            print("  Fitting open-loop schedule (grid search)...")
            t0 = time.time()
            ol_params = fit_openloop(train_mats, r, K=15, loss="fro",
                                      verbose=False)
            print(f"  Open-loop fit: params={ol_params} "
                  f"({time.time()-t0:.1f}s)")
            methods["Openloop@15"] = lambda W0, H0: run_openloop(
                X_test, r, ol_params, 15, loss="fro", W0=W0, H0=H0)
            methods["Openloop@50"] = lambda W0, H0: run_openloop(
                X_test, r, ol_params, 50, loss="fro", W0=W0, H0=H0)

        res = multiseed_eval(X_test, labels_test, r, methods,
                              n_seeds=CONFIG["olivetti_test_seeds"], loss="fro")
        summary = summarize(res)
        tables.append(format_table(summary, "Olivetti Faces (Frobenius)",
                                     "Olivetti 4096x100 test (unseen subjects)",
                                     K=15))
        for name, v in summary.items():
            print(f"  {name:30s} ARI={v['ari'][0]:.3f}±{v['ari'][1]:.3f}  "
                  f"ACC={v['acc'][0]:.3f}  NMI={v['nmi'][0]:.3f}  "
                  f"rel={v['recon'][0]:.3f}  "
                  f"N-Orth={v['norm_orth'][0]:.3f}  "
                  f"d_min={v['d_min'][0]:.3f}")

    # ----------------------------------------------------------
    # Table 4: 20Newsgroups (KL), 5 test seeds
    # ----------------------------------------------------------
    if CONFIG["run_newsgroups"]:
        print("\n" + "=" * 70)
        print(f"Table 4: 20Newsgroups (KL, K=15 & K=50, "
              f"{CONFIG['newsgroups_test_seeds']} seeds)")
        print("=" * 70)
        X, labels = load_20newsgroups_data(
            K=CONFIG["newsgroups_K"],
            max_features=CONFIG["newsgroups_max_features"],
            max_docs=CONFIG["newsgroups_max_docs"], loss="kl")
        r = CONFIG["newsgroups_K"]
        N = X.shape[1]; n_train = int(0.8 * N)
        X_train = X[:, :n_train]; X_test = X[:, n_train:]
        labels_test = labels[n_train:]

        train_mats = [X_train[:, torch.randint(0, n_train, (80,))]
                      for _ in range(8)]
        model_ng = _train_learned(r, 15, seed=0, use_sample=False,
                                   penalty="linear", loss="kl",
                                   data_override=train_mats)
        model_ng_zs = _train_learned(r, 15, seed=0, use_sample=False,
                                      penalty="linear", loss="kl", n_train=8)

        methods = {
            "Fixed_eta1_const (KL)": lambda W0, H0: admm_onmf(
                X_test, r, n_iters=15, loss="kl", penalty="linear",
                W0=W0, H0=H0, init_eta=1.0, use_continuation=False)[:3],
            "Fixed_eta10_const (KL)": lambda W0, H0: admm_onmf(
                X_test, r, n_iters=15, loss="kl", penalty="linear",
                W0=W0, H0=H0, init_eta=10.0, use_continuation=False)[:3],
            "Learned-Global 0shot (KL)": lambda W0, H0: model_ng_zs.unroll(
                X_test, r, K_unroll=15, W0=W0, H0=H0),
            "Learned-Global in-dom (KL)": lambda W0, H0: model_ng.unroll(
                X_test, r, K_unroll=15, W0=W0, H0=H0),
            "Fixed@50 (cont, KL)": lambda W0, H0: admm_onmf(
                X_test, r, n_iters=50, loss="kl", penalty="linear",
                W0=W0, H0=H0, init_eta=1.0, use_continuation=True,
                eta_growth=1.05, eta_max=500.0)[:3],
            "Learned-Global (15+35 cont, KL)": lambda W0, H0: _learned_then_refine(
                X_test, r, model_ng, W0, H0, loss="kl"),
        }

        if CONFIG["fit_openloop"]:
            print("  Fitting open-loop schedule (grid search)...")
            t0 = time.time()
            ol_params = fit_openloop(train_mats, r, K=15, loss="kl",
                                      verbose=False)
            print(f"  Open-loop fit: params={ol_params} "
                  f"({time.time()-t0:.1f}s)")
            methods["Openloop@15 (KL)"] = lambda W0, H0: run_openloop(
                X_test, r, ol_params, 15, loss="kl", W0=W0, H0=H0)
            methods["Openloop@50 (KL)"] = lambda W0, H0: run_openloop(
                X_test, r, ol_params, 50, loss="kl", W0=W0, H0=H0)

        res = multiseed_eval(X_test, labels_test, r, methods,
                              n_seeds=CONFIG["newsgroups_test_seeds"], loss="kl")
        summary = summarize(res)
        tables.append(format_table(summary, "20Newsgroups (KL)",
                                     f"{CONFIG['newsgroups_K']} cats, "
                                     f"{X_test.shape[1]} test docs",
                                     K=15, loss="kl"))
        for name, v in summary.items():
            print(f"  {name:34s} ARI={v['ari'][0]:.3f}±{v['ari'][1]:.3f}  "
                  f"ACC={v['acc'][0]:.3f}  NMI={v['nmi'][0]:.3f}  "
                  f"KL={v['recon'][0]:.2f}  "
                  f"N-Orth={v['norm_orth'][0]:.3f}  "
                  f"d_min={v['d_min'][0]:.3f}")

    # ----------------------------------------------------------
    # Save
    # ----------------------------------------------------------
    if tables:
        with open("paper_tables_v4.md", "w") as f:
            f.write("# Paper Tables (v4)\n\n")
            f.write("\n\n".join(tables))
        print("\n  Saved paper_tables_v4.md")

    plot_convergence()


if __name__ == "__main__":
    main()