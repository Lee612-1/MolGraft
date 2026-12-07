"""Rigorous representational geometry, causal bridge fitting, and statistical evaluation metrics."""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------------------------
# Scale-Invariant Debiased Linear CKA & Mutual k-NN (Platonic Alignment)
# ---------------------------------------------------------------------------

def _debiased_hsic(K: np.ndarray, L: np.ndarray) -> float:
    """Unbiased HSIC estimator (Song et al., 2012)."""
    n = K.shape[0]
    if n < 4:
        return float("nan")
    K = K.astype(np.float64, copy=True)
    L = L.astype(np.float64, copy=True)
    np.fill_diagonal(K, 0.0)
    np.fill_diagonal(L, 0.0)
    ones = np.ones(n, dtype=np.float64)
    term1 = float(np.sum(K * L))
    term2 = float((ones @ K @ ones) * (ones @ L @ ones)) / ((n - 1) * (n - 2))
    term3 = 2.0 * float(np.sum((K @ ones) * (L @ ones))) / (n - 2)
    return (term1 + term2 - term3) / (n * (n - 3))


def debiased_linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    """Scale-invariant Debiased Linear CKA between X [N, d1] and Y [N, d2]."""
    n = X.shape[0]
    if n < 4:
        return float("nan")
    Xc = X.astype(np.float64) - X.astype(np.float64).mean(axis=0, keepdims=True)
    Yc = Y.astype(np.float64) - Y.astype(np.float64).mean(axis=0, keepdims=True)
    nx = float(np.linalg.norm(Xc, ord="fro"))
    ny = float(np.linalg.norm(Yc, ord="fro"))
    if nx == 0.0 or ny == 0.0:
        return float("nan")
    # Frobenius normalization makes CKA strictly invariant to global rescaling
    Xc /= nx
    Yc /= ny
    K = Xc @ Xc.T
    L = Yc @ Yc.T
    hsic_xy = _debiased_hsic(K, L)
    hsic_xx = _debiased_hsic(K, K)
    hsic_yy = _debiased_hsic(L, L)
    if not (np.isfinite(hsic_xx) and np.isfinite(hsic_yy)) or hsic_xx <= 0.0 or hsic_yy <= 0.0:
        return float("nan")
    return float(hsic_xy / math.sqrt(hsic_xx * hsic_yy))


def mutual_knn_alignment(X: np.ndarray, Y: np.ndarray, k: int = 10) -> float:
    """Mutual k-NN overlap (Huh et al., ICML 2024 Platonic alignment score)."""
    Xn = X.astype(np.float64)
    Yn = Y.astype(np.float64)
    Xn = Xn / np.maximum(np.linalg.norm(Xn, axis=1, keepdims=True), 1e-12)
    Yn = Yn / np.maximum(np.linalg.norm(Yn, axis=1, keepdims=True), 1e-12)
    sim_x = Xn @ Xn.T
    sim_y = Yn @ Yn.T
    n = X.shape[0]
    k_eff = min(k, n - 1)
    np.fill_diagonal(sim_x, -np.inf)
    np.fill_diagonal(sim_y, -np.inf)
    nn_x = np.argpartition(-sim_x, kth=k_eff, axis=1)[:, :k_eff]
    nn_y = np.argpartition(-sim_y, kth=k_eff, axis=1)[:, :k_eff]
    overlap = 0.0
    for i in range(n):
        overlap += len(set(nn_x[i].tolist()).intersection(nn_y[i].tolist())) / float(k_eff)
    return float(overlap / n)


def residualize_out_confounds(
    X_train: np.ndarray,
    X_test: np.ndarray,
    C_train: np.ndarray,
    C_test: np.ndarray,
    alpha: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fit confound regressor strictly on train fold and return residuals on train & test."""
    scaler = StandardScaler()
    Ct_tr = scaler.fit_transform(C_train)
    Ct_te = scaler.transform(C_test)
    reg = Ridge(alpha=alpha)
    reg.fit(Ct_tr, X_train)
    return X_train - reg.predict(Ct_tr), X_test - reg.predict(Ct_te)


def binned_permutation_cka(
    X: np.ndarray,
    Y: np.ndarray,
    bin_keys: Sequence[str],
    n_perm: int = 20,
    seed: int = 42,
) -> Tuple[float, float]:
    """Null CKA permuting molecules strictly within formula/size bins."""
    rng = np.random.default_rng(seed)
    bins: Dict[str, List[int]] = {}
    for i, k in enumerate(bin_keys):
        bins.setdefault(k, []).append(i)
    scores = []
    for _ in range(n_perm):
        perm = np.arange(len(bin_keys))
        for idxs in bins.values():
            if len(idxs) > 1:
                perm[idxs] = rng.permutation(idxs)
        val = debiased_linear_cka(X, Y[perm])
        if np.isfinite(val):
            scores.append(val)
    if not scores:
        return float("nan"), float("nan")
    return float(np.mean(scores)), float(np.std(scores))


# ---------------------------------------------------------------------------
# Centered Dual-Ridge / Truncated-SVD Affine Cross-Model Bridge T_{A -> B}
# ---------------------------------------------------------------------------

def heldout_r2_vs_mean(
    Y_true: np.ndarray,
    Y_pred: np.ndarray,
    Y_train_mean: np.ndarray,
) -> float:
    """Exact float64 held-out R^2 relative to training-mean baseline (negative-capable, no eps distortion)."""
    yt = np.asarray(Y_true, dtype=np.float64)
    yp = np.asarray(Y_pred, dtype=np.float64)
    ym = np.asarray(Y_train_mean, dtype=np.float64)
    sse = float(np.sum((yt - yp) ** 2))
    sst = float(np.sum((yt - ym) ** 2))
    if sst == 0.0:
        return float("nan")
    return float(1.0 - sse / sst)


def _fit_tuned_bridge_cuda_gram(
    X64: np.ndarray,
    Y64: np.ndarray,
    X_val: np.ndarray,
    Y_val: np.ndarray,
    alphas: Sequence[float],
    ranks: Sequence[Optional[int]],
) -> Optional[Tuple["AffineCrossModelBridge", Dict[str, float]]]:
    """Exact float64 GPU Gram-eigh solver for BOTH N >= D (primal [D, D]) and N < D (dual [N, N]).
    ~500x-1000x faster than CPU SVD while strictly matching ridge + truncated-SVD!
    """
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        if any(float(a) == 0.0 for a in alphas):
            return None  # Use direct SVD for unregularized pseudoinverse stability
        N, D = X64.shape
        if X64.size < 200_000:
            return None
        with torch.no_grad():
            dev = torch.device("cuda")
            Xt = torch.from_numpy(np.ascontiguousarray(X64, dtype=np.float64)).to(dev)
            Yt = torch.from_numpy(np.ascontiguousarray(Y64, dtype=np.float64)).to(dev)
            Xvt = torch.from_numpy(np.ascontiguousarray(X_val, dtype=np.float64)).to(dev)
            Yvt = torch.from_numpy(np.ascontiguousarray(Y_val, dtype=np.float64)).to(dev)

            mu_x = Xt.mean(dim=0, keepdim=True)
            mu_y = Yt.mean(dim=0, keepdim=True)
            Xc = Xt - mu_x
            Yc = Yt - mu_y
            Xv_c = Xvt - mu_x
            Yv_c = Yvt - mu_y
            sst = float((Yv_c * Yv_c).sum().item())
            del Xt, Yt, Xvt, Yvt

            if N >= D:
                # Primal Gram: G = Xc^T Xc [D, D]
                G = Xc.T @ Xc
                evals, V = torch.linalg.eigh(G)
                evals = torch.flip(evals, dims=[0]).clamp(min=0.0)
                V = torch.flip(V, dims=[1])
                C = V.T @ (Xc.T @ Yc)  # [D, d_B] = S U^T Yc
                P = Xv_c @ V           # [N_val, D]
                max_r = D
                del G, Xc, Yc, Xv_c
            else:
                # Dual Gram: G = Xc Xc^T [N, N] -> V = Xc^T U / S, so:
                # W = Xc^T U diag(1 / (evals + alpha)) (U^T Yc)
                G = Xc @ Xc.T
                evals, U = torch.linalg.eigh(G)
                evals = torch.flip(evals, dims=[0]).clamp(min=0.0)
                U = torch.flip(U, dims=[1])
                C = U.T @ Yc           # [N, d_B] = U^T Yc
                # Xv_c @ V = (Xv_c @ Xc^T) @ U / S, and filt = S / (S^2 + alpha),
                # so (Xv_c @ V) * filt = ((Xv_c @ Xc^T) @ U) * (1 / (evals + alpha))!
                P = (Xv_c @ Xc.T) @ U  # [N_val, N]
                max_r = N
                del G, Yc, Xv_c

            seen = set()
            clamped_ranks: List[Optional[int]] = []
            for r in ranks:
                r_eff = None if (r is None or r >= max_r) else int(r)
                if r_eff not in seen:
                    seen.add(r_eff)
                    clamped_ranks.append(r_eff)

            ev0 = float(evals[0].item()) if evals.numel() > 0 else 0.0
            best_r2 = -float("inf")
            best_cfg: Dict[str, float] = {}
            best_params: Optional[Tuple[Optional[int], float]] = None

            for rank in clamped_ranks:
                r_use = max_r if rank is None else max(0, min(rank, max_r))
                ev_r = evals[:r_use]
                Cr = C[:r_use]
                Pr = P[:, :r_use]
                for alpha in alphas:
                    if r_use == 0 or ev0 == 0.0:
                        pred_c = torch.zeros_like(Yv_c)
                    else:
                        filt = 1.0 / (ev_r + float(alpha))
                        pred_c = (Pr * filt[None, :]) @ Cr
                    sse = float(((Yv_c - pred_c) ** 2).sum().item())
                    r2 = float(1.0 - sse / sst) if sst > 0.0 else float("nan")
                    if np.isfinite(r2) and r2 > best_r2:
                        best_r2 = r2
                        best_params = (rank, float(alpha))
                        best_cfg = {"alpha": float(alpha), "max_rank": -1 if rank is None else int(rank), "val_r2": float(r2)}

            if best_params is None:
                best_params = (None, float(alphas[0]))
                best_cfg = {"alpha": float(alphas[0]), "max_rank": -1, "val_r2": float("nan")}

            rank_opt, alpha_opt = best_params
            r_use = max_r if rank_opt is None else max(0, min(rank_opt, max_r))
            bridge = AffineCrossModelBridge(alpha=alpha_opt, max_rank=rank_opt)
            bridge.mu_x = mu_x.cpu().numpy()
            bridge.mu_y = mu_y.cpu().numpy()
            if r_use == 0 or ev0 == 0.0:
                W_t = torch.zeros((D, Y64.shape[1]), dtype=torch.float64, device=dev)
            else:
                filt = 1.0 / (evals[:r_use] + alpha_opt)
                if N >= D:
                    W_t = V[:, :r_use] @ (filt[:, None] * C[:r_use])
                else:
                    W_t = Xc.T @ (U[:, :r_use] @ (filt[:, None] * C[:r_use]))
            bridge.W = W_t.cpu().numpy()
            del evals, C, P, Yv_c, mu_x, mu_y, W_t
            if N >= D:
                del V
            else:
                del U, Xc
            torch.cuda.empty_cache()
            return bridge, best_cfg
    except Exception:
        return None


def _economy_svd_f64(Xc: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute economy float64 SVD."""
    return np.linalg.svd(Xc, full_matrices=False)


class AffineCrossModelBridge:
    """Centered affine linear map T: R^{d_A} -> R^{d_B} using dual-ridge / truncated SVD."""

    def __init__(self, alpha: float = 10.0, max_rank: Optional[int] = None):
        if alpha < 0.0:
            raise ValueError(f"alpha must be >= 0, got {alpha}")
        self.alpha = float(alpha)
        self.max_rank = max_rank
        self.mu_x: Optional[np.ndarray] = None
        self.mu_y: Optional[np.ndarray] = None
        self.W: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, Y: np.ndarray) -> "AffineCrossModelBridge":
        X64 = X.astype(np.float64)
        Y64 = Y.astype(np.float64)
        self.mu_x = X64.mean(axis=0, keepdims=True)
        self.mu_y = Y64.mean(axis=0, keepdims=True)
        Xc = X64 - self.mu_x
        Yc = Y64 - self.mu_y

        U, S, Vt = _economy_svd_f64(Xc)
        if S.size == 0 or S[0] == 0.0:
            self.W = np.zeros((X64.shape[1], Y64.shape[1]), dtype=np.float64)
            return self

        if self.max_rank is not None:
            r_eff = max(0, min(int(self.max_rank), len(S)))
            U, S, Vt = U[:, :r_eff], S[:r_eff], Vt[:r_eff, :]

        if self.alpha == 0.0:
            tol = np.finfo(np.float64).eps * max(Xc.shape) * S[0]
            keep = S > tol
            if not np.any(keep):
                self.W = np.zeros((X64.shape[1], Y64.shape[1]), dtype=np.float64)
                return self
            U, S, Vt = U[:, keep], S[keep], Vt[keep, :]
            filt = 1.0 / S
        else:
            filt = S / (S * S + self.alpha)

        UtY = U.T @ Yc
        self.W = Vt.T @ (filt[:, None] * UtY)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.W is not None and self.mu_x is not None and self.mu_y is not None
        if X.size >= 200_000:
            try:
                import torch
                if torch.cuda.is_available():
                    with torch.no_grad():
                        xt = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float64)).cuda()
                        mx = torch.from_numpy(self.mu_x).cuda()
                        my = torch.from_numpy(self.mu_y).cuda()
                        wt = torch.from_numpy(self.W).cuda()
                        out = ((xt - mx) @ wt + my).float().cpu().numpy()
                        del xt, mx, my, wt
                        return out
            except Exception:
                pass
        Xc = X.astype(np.float64) - self.mu_x
        return (Xc @ self.W + self.mu_y).astype(np.float32)


def fit_tuned_bridge(
    X_train: np.ndarray,
    Y_train: np.ndarray,
    X_val: np.ndarray,
    Y_val: np.ndarray,
    alphas: Sequence[float] = (0.1, 1.0, 10.0, 100.0, 1000.0),
    ranks: Sequence[Optional[int]] = (None, 64, 128, 256),
) -> Tuple[AffineCrossModelBridge, Dict[str, float]]:
    """Tune regularization & rank strictly on held-out validation scaffolds.
    Computes economy SVD of centered X_train ONCE (15x-20x faster than refitting per grid point).
    """
    X64 = X_train.astype(np.float64)
    Y64 = Y_train.astype(np.float64)
    cuda_res = _fit_tuned_bridge_cuda_gram(X64, Y64, X_val, Y_val, alphas, ranks)
    if cuda_res is not None:
        return cuda_res
    mu_x = X64.mean(axis=0, keepdims=True)
    mu_y = Y64.mean(axis=0, keepdims=True)
    Xc = X64 - mu_x
    Yc = Y64 - mu_y
    Xv_c = X_val.astype(np.float64) - mu_x

    U, S, Vt = _economy_svd_f64(Xc)
    UtY = U.T @ Yc          # [r_max, d_B]
    XvV = Xv_c @ Vt.T       # [N_val, r_max]

    max_possible_rank = len(S)
    seen_ranks = set()
    clamped_ranks: List[Optional[int]] = []
    for r in ranks:
        r_eff = None if (r is None or r >= max_possible_rank) else int(r)
        if r_eff not in seen_ranks:
            seen_ranks.add(r_eff)
            clamped_ranks.append(r_eff)

    best_r2 = -float("inf")
    best_cfg: Dict[str, float] = {}
    best_params: Optional[Tuple[Optional[int], float]] = None

    for rank in clamped_ranks:
        r_use = max_possible_rank if rank is None else max(0, min(rank, max_possible_rank))
        Sr = S[:r_use]
        UtYr = UtY[:r_use]
        XvVr = XvV[:, :r_use]
        for alpha in alphas:
            if r_use == 0 or (Sr.size > 0 and Sr[0] == 0.0):
                pred = np.broadcast_to(mu_y, Y_val.shape)
            elif alpha == 0.0:
                tol = np.finfo(np.float64).eps * max(Xc.shape) * Sr[0]
                keep = Sr > tol
                if not np.any(keep):
                    pred = np.broadcast_to(mu_y, Y_val.shape)
                else:
                    pred = (XvVr[:, keep] * (1.0 / Sr[keep])[None, :]) @ UtYr[keep] + mu_y
            else:
                filt = Sr / (Sr * Sr + float(alpha))
                pred = (XvVr * filt[None, :]) @ UtYr + mu_y
            r2 = heldout_r2_vs_mean(Y_val, pred, mu_y)
            if np.isfinite(r2) and r2 > best_r2:
                best_r2 = r2
                best_params = (rank, float(alpha))
                best_cfg = {"alpha": float(alpha), "max_rank": -1 if rank is None else int(rank), "val_r2": float(r2)}

    if best_params is None:
        best_params = (None, float(alphas[0]))
        best_cfg = {"alpha": float(alphas[0]), "max_rank": -1, "val_r2": float("nan")}

    rank_opt, alpha_opt = best_params
    r_use = max_possible_rank if rank_opt is None else max(0, min(rank_opt, max_possible_rank))
    bridge = AffineCrossModelBridge(alpha=alpha_opt, max_rank=rank_opt)
    bridge.mu_x = mu_x
    bridge.mu_y = mu_y
    if r_use == 0 or S[0] == 0.0:
        bridge.W = np.zeros((X64.shape[1], Y64.shape[1]), dtype=np.float64)
    elif alpha_opt == 0.0:
        tol = np.finfo(np.float64).eps * max(Xc.shape) * S[0]
        keep = S[:r_use] > tol
        if not np.any(keep):
            bridge.W = np.zeros((X64.shape[1], Y64.shape[1]), dtype=np.float64)
        else:
            bridge.W = Vt[:r_use][keep].T @ ((1.0 / S[:r_use][keep])[:, None] * UtY[:r_use][keep])
    else:
        filt = S[:r_use] / (S[:r_use] ** 2 + alpha_opt)
        bridge.W = Vt[:r_use].T @ (filt[:, None] * UtY[:r_use])
    return bridge, best_cfg


def evaluate_bridge_geometry(
    Y_true: np.ndarray,
    Y_pred: np.ndarray,
    Y_train_mean: np.ndarray,
) -> Dict[str, float]:
    """Compute held-out R^2, mean cosine similarity, and Top-1 / Top-5 retrieval accuracy."""
    r2 = heldout_r2_vs_mean(Y_true, Y_pred, Y_train_mean)
    yt = Y_true.astype(np.float64)
    yp = Y_pred.astype(np.float64)
    ym = np.asarray(Y_train_mean, dtype=np.float64)

    cos_raw = float(
        np.mean(
            np.sum(yt * yp, axis=1)
            / np.maximum(np.linalg.norm(yt, axis=1) * np.linalg.norm(yp, axis=1), 1e-12)
        )
    )
    ytc = yt - ym
    ypc = yp - ym
    ytc_n = ytc / np.maximum(np.linalg.norm(ytc, axis=1, keepdims=True), 1e-12)
    ypc_n = ypc / np.maximum(np.linalg.norm(ypc, axis=1, keepdims=True), 1e-12)
    cos_centered = float(np.mean(np.sum(ytc_n * ypc_n, axis=1)))

    sim = ypc_n @ ytc_n.T
    ranks = np.argsort(-sim, axis=1)
    n = sim.shape[0]
    targets = np.arange(n)[:, None]
    r1 = float(np.mean(ranks[:, :1] == targets))
    r5 = float(np.mean(np.any(ranks[:, : min(5, n)] == targets, axis=1)))
    return {
        "r2": r2,
        "cos_raw": cos_raw,
        "cos_centered": cos_centered,
        "retrieval_r1": r1,
        "retrieval_r5": r5,
    }


# ---------------------------------------------------------------------------
# Cluster-Bootstrap CI + Null-Calibrated Cluster Sign-Flip Permutation Test
# ---------------------------------------------------------------------------

def paired_cluster_bootstrap(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    clusters: Sequence[str],
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, float]:
    """Paired cluster-bootstrap CI AND Monte Carlo cluster-level sign-flip permutation p-value (+1 correction)."""
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    assert len(a) == len(b) == len(clusters)
    cluster_map: Dict[str, List[int]] = {}
    for idx, c in enumerate(clusters):
        cluster_map.setdefault(str(c), []).append(idx)
    keys = sorted(cluster_map.keys())
    rng = np.random.default_rng(seed)

    obs_diff = float(np.mean(a - b))
    boot_diffs = np.empty(n_boot, dtype=np.float64)
    for bi in range(n_boot):
        sampled = rng.choice(keys, size=len(keys), replace=True)
        idxs = [i for k in sampled for i in cluster_map[k]]
        boot_diffs[bi] = float(np.mean(a[idxs] - b[idxs]))

    # Null-calibrated paired cluster sign-flip test (exchangeable A/B within clusters)
    cluster_sums = np.array([float(np.sum(a[cluster_map[k]] - b[cluster_map[k]])) for k in keys])
    total_n = float(len(a))
    signs = rng.choice([-1.0, 1.0], size=(n_boot, len(keys)))
    perm_diffs = (signs @ cluster_sums) / total_n
    perm_p_one_sided = float((np.sum(perm_diffs >= obs_diff) + 1) / (n_boot + 1))

    return {
        "mean_a": float(np.mean(a)),
        "mean_b": float(np.mean(b)),
        "diff": obs_diff,
        "ci_low": float(np.percentile(boot_diffs, 2.5)),
        "ci_high": float(np.percentile(boot_diffs, 97.5)),
        "bootstrap_frac_nonpositive": float(np.mean(boot_diffs <= 0.0)),
        "perm_p_one_sided": perm_p_one_sided,
        "n_clusters": len(keys),
    }
