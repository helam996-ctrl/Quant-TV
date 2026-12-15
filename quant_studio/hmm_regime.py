from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment


@dataclass(frozen=True)
class HMMConfig:
    n_states: int = 3
    features: Tuple[str, ...] = ("log_ret", "realized_vol", "log_vol_z")
    train_window: int = 500
    expanding: bool = False
    test_window: int = 200
    refit_step: int = 200
    embargo_bars: int = 5
    min_train_size: int = 120
    n_inits: int = 4
    max_iter: int = 25
    tol: float = 1e-4
    seed: int = 42
    vol_shift_tol: float = 0.65

    def config_hash(self) -> str:
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode("utf-8")).hexdigest()[:16]


_HMM_FIT_CACHE: Dict[Tuple[str, int, int], Dict[str, Any]] = {}


def compute_causal_hmm_features(df: pd.DataFrame, vol_window: int = 12, z_window: int = 48) -> np.ndarray:
    """Compute strictly causal features [log_ret, realized_vol, log_vol_z] at each bar t using <= t only."""
    close = np.maximum(df["close"].to_numpy(dtype=float), 1e-9)
    log_ret = np.diff(np.log(close), prepend=np.log(close[0]))

    if "high" in df.columns and "low" in df.columns:
        hi = np.maximum(df["high"].to_numpy(dtype=float), 1e-9)
        lo = np.maximum(df["low"].to_numpy(dtype=float), 1e-9)
        park = np.sqrt(np.maximum(np.log(hi / lo) ** 2, 0.0) / (4.0 * np.log(2.0)))
        realized_vol = pd.Series(park).rolling(vol_window, min_periods=1).mean().to_numpy(dtype=float)
    else:
        realized_vol = pd.Series(log_ret).rolling(vol_window, min_periods=2).std().fillna(0.0).to_numpy(dtype=float)

    if "volume" in df.columns:
        lv = np.log1p(np.maximum(df["volume"].to_numpy(dtype=float), 0.0))
        s = pd.Series(lv)
        mu = s.rolling(z_window, min_periods=5).mean().bfill().fillna(0.0)
        sd = s.rolling(z_window, min_periods=5).std().bfill().replace(0.0, 1.0).fillna(1.0)
        log_vol_z = ((s - mu) / sd).clip(-5.0, 5.0).to_numpy(dtype=float)
    else:
        log_vol_z = np.zeros(len(df), dtype=float)

    return np.column_stack([log_ret, realized_vol, log_vol_z])


def _log_gaussian_diag(X: np.ndarray, means: np.ndarray, vars_: np.ndarray) -> np.ndarray:
    """Compute log N(x_t | mu_k, diag(var_k)) of shape (T, K)."""
    T, D = X.shape
    K = means.shape[0]
    out = np.empty((T, K), dtype=float)
    for k in range(K):
        v = np.maximum(vars_[k], 1e-6)
        diff = X - means[k]
        out[:, k] = -0.5 * (D * np.log(2.0 * np.pi) + np.sum(np.log(v)) + np.sum((diff * diff) / v, axis=1))
    return out


def _forward_log(log_emit: np.ndarray, pi: np.ndarray, A: np.ndarray) -> Tuple[np.ndarray, float]:
    """Causal forward algorithm: alpha[t] = P(S_t | x_0..t). Returns (filtered_probs, total_loglik)."""
    T, K = log_emit.shape
    log_A = np.log(np.maximum(A, 1e-12))
    log_pi = np.log(np.maximum(pi, 1e-12))
    alpha = np.empty((T, K), dtype=float)
    total_ll = 0.0

    # t = 0
    la = log_pi + log_emit[0]
    m0 = float(np.max(la))
    c0 = m0 + float(np.log(np.sum(np.exp(la - m0))))
    alpha[0] = np.exp(la - c0)
    total_ll += c0

    # t >= 1 (strictly causal: uses alpha[t-1] and log_emit[t] only)
    for t in range(1, T):
        # log sum_i alpha[t-1, i] * A[i, j]
        prev_log = np.log(np.maximum(alpha[t - 1], 1e-300))[:, None] + log_A
        mj = np.max(prev_log, axis=0)
        pred_log = mj + np.log(np.sum(np.exp(prev_log - mj), axis=0))
        lt = pred_log + log_emit[t]
        mt = float(np.max(lt))
        ct = mt + float(np.log(np.sum(np.exp(lt - mt))))
        alpha[t] = np.exp(lt - ct)
        total_ll += ct

    return alpha, total_ll


def _backward_log(log_emit: np.ndarray, A: np.ndarray) -> np.ndarray:
    """Backward pass ONLY used inside training-window EM on data strictly < t0."""
    T, K = log_emit.shape
    log_A = np.log(np.maximum(A, 1e-12))
    log_beta = np.zeros((T, K), dtype=float)
    for t in range(T - 2, -1, -1):
        nxt = log_A + log_emit[t + 1][None, :] + log_beta[t + 1][None, :]
        mx = np.max(nxt, axis=1)
        log_beta[t] = mx + np.log(np.sum(np.exp(nxt - mx[:, None]), axis=1))
    return log_beta


def _fit_hmm_em(X_train: np.ndarray, cfg: HMMConfig, rng: np.random.Generator) -> Tuple[Optional[Dict[str, Any]], bool]:
    """Fit diagonal-covariance Gaussian HMM on X_train with n_inits restarts."""
    T, D = X_train.shape
    K = cfg.n_states
    scaler_mean = np.mean(X_train, axis=0)
    scaler_std = np.where(np.std(X_train, axis=0) > 1e-8, np.std(X_train, axis=0), 1.0)
    Xs = (X_train - scaler_mean) / scaler_std

    best_model = None
    best_ll = -np.inf
    any_converged = False

    # Sort indices by realized_vol (col 1) for sensible init anchors
    vol_q = np.quantile(Xs[:, 1], np.linspace(0.15, 0.85, K))

    for init_i in range(cfg.n_inits):
        means = np.zeros((K, D), dtype=float)
        for k in range(K):
            means[k] = np.mean(Xs, axis=0) + rng.normal(0.0, 0.25, size=D)
            means[k, 1] = vol_q[k] + rng.normal(0.0, 0.05)
        vars_ = np.ones((K, D), dtype=float)
        pi = np.full(K, 1.0 / K)
        A = np.full((K, K), 0.1 / max(K - 1, 1))
        np.fill_diagonal(A, 0.9)
        A /= A.sum(axis=1, keepdims=True)

        prev_ll = -np.inf
        converged = False
        for _ in range(cfg.max_iter):
            log_emit = _log_gaussian_diag(Xs, means, vars_)
            alpha, ll = _forward_log(log_emit, pi, A)
            log_beta = _backward_log(log_emit, A)

            log_alpha = np.log(np.maximum(alpha, 1e-300))
            log_gamma = log_alpha + log_beta
            mg = np.max(log_gamma, axis=1, keepdims=True)
            gamma = np.exp(log_gamma - mg)
            gamma /= np.maximum(gamma.sum(axis=1, keepdims=True), 1e-12)

            # Update pi, A, means, vars
            pi = np.maximum(gamma[0], 1e-4)
            pi /= pi.sum()

            log_A = np.log(np.maximum(A, 1e-12))
            xi_sum = np.zeros((K, K), dtype=float)
            for t in range(T - 1):
                mat = log_alpha[t][:, None] + log_A + log_emit[t + 1][None, :] + log_beta[t + 1][None, :]
                mm = float(np.max(mat))
                xi_t = np.exp(mat - mm)
                s = float(np.sum(xi_t))
                if s > 0:
                    xi_sum += xi_t / s
            A = np.maximum(xi_sum, 1e-4)
            A /= A.sum(axis=1, keepdims=True)

            nk = np.maximum(gamma.sum(axis=0), 1e-4)
            means = (gamma.T @ Xs) / nk[:, None]
            for k in range(K):
                diff = Xs - means[k]
                vars_[k] = np.maximum((gamma[:, k][:, None] * (diff * diff)).sum(axis=0) / nk[k], 1e-3)

            if abs(ll - prev_ll) < cfg.tol:
                converged = True
                break
            prev_ll = ll

        if converged:
            any_converged = True
        if np.isfinite(prev_ll) and prev_ll > best_ll:
            best_ll = prev_ll
            best_model = {
                "pi": pi,
                "A": A,
                "means": means,
                "vars": vars_,
                "scaler_mean": scaler_mean,
                "scaler_std": scaler_std,
                "log_likelihood": float(best_ll),
                "converged": converged,
            }

    return best_model, any_converged


def _relabel_and_check_stability(
    model: Dict[str, Any],
    prev_model: Optional[Dict[str, Any]],
    cfg: HMMConfig,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Relabel states by (mean realized_vol, mean log_ret) and check Hungarian swap vs prev_model."""
    K = cfg.n_states
    # Unscaled emission means for interpretable sorting & stability tracking
    raw_means = model["means"] * model["scaler_std"] + model["scaler_mean"]
    raw_vars = model["vars"] * (model["scaler_std"] ** 2)

    order = sorted(range(K), key=lambda k: (float(raw_means[k, 1]), float(raw_means[k, 0])))
    perm = np.array(order, dtype=int)

    relabeled = {
        "pi": model["pi"][perm],
        "A": model["A"][perm][:, perm],
        "means": model["means"][perm],
        "vars": model["vars"][perm],
        "raw_means": raw_means[perm],
        "raw_vars": raw_vars[perm],
        "scaler_mean": model["scaler_mean"],
        "scaler_std": model["scaler_std"],
        "log_likelihood": model["log_likelihood"],
        "converged": model["converged"],
    }

    swap_detected = False
    shift_flagged = False
    if prev_model is not None:
        prev_raw = prev_model["raw_means"]
        cost_mat = np.linalg.norm(relabeled["raw_means"][:, None, :] - prev_raw[None, :, :], axis=2)
        row_ind, col_ind = linear_sum_assignment(cost_mat)
        swap_detected = bool(any(r != c for r, c in zip(row_ind, col_ind)))
        vol_denom = np.maximum(np.abs(prev_raw[:, 1]), 1e-6)
        vol_shift = float(np.max(np.abs(relabeled["raw_means"][:, 1] - prev_raw[:, 1]) / vol_denom))
        shift_flagged = vol_shift > cfg.vol_shift_tol

    stability = {
        "emission_means": np.round(relabeled["raw_means"], 6).tolist(),
        "emission_vars": np.round(relabeled["raw_vars"], 8).tolist(),
        "transition_matrix": np.round(relabeled["A"], 4).tolist(),
        "swap_detected": swap_detected,
        "shift_flagged": shift_flagged,
        "converged": relabeled["converged"],
        "log_likelihood": round(relabeled["log_likelihood"], 2),
    }
    return relabeled, stability


def run_walk_forward_hmm(df: pd.DataFrame, cfg: Optional[HMMConfig] = None) -> Dict[str, Any]:
    """Run strictly causal walk-forward HMM with embargo, forward-only filtering, and 1-bar lag."""
    cfg = cfg or HMMConfig()
    n = len(df)
    K = cfg.n_states
    X = compute_causal_hmm_features(df)
    c_hash = cfg.config_hash()

    regimes = np.full(n, -1, dtype=int)
    probs = np.full((n, K), np.nan, dtype=float)
    warnings: List[str] = []
    stability_reports: List[Dict[str, Any]] = []
    fit_windows: List[Dict[str, int]] = []

    rng = np.random.default_rng(cfg.seed)
    prev_model: Optional[Dict[str, Any]] = None

    first_test = cfg.min_train_size + cfg.embargo_bars
    if n <= first_test:
        warnings.append(f"HMM skipped: bars={n} <= min_train_size+embargo={first_test}")
        return {
            "regimes": regimes,
            "probs": probs,
            "stability_reports": stability_reports,
            "fit_windows": fit_windows,
            "warnings": warnings,
        }

    for t0 in range(first_test, n, cfg.refit_step):
        t1 = min(n, t0 + cfg.test_window)
        train_end = t0 - cfg.embargo_bars
        train_start = 0 if cfg.expanding else max(0, train_end - cfg.train_window)
        if train_end - train_start < cfg.min_train_size:
            continue

        cache_key = (c_hash, train_start, train_end)
        if cache_key in _HMM_FIT_CACHE:
            model = _HMM_FIT_CACHE[cache_key]
            stab = {"cached": True, "train_start": train_start, "train_end": train_end, "test_start": t0, "test_end": t1}
        else:
            raw_model, any_conv = _fit_hmm_em(X[train_start:train_end], cfg, rng)
            if raw_model is None or not any_conv:
                warnings.append(f"HMM refit at [{train_start}:{train_end}) did not converge; falling back to previous model.")
                if prev_model is None:
                    continue
                model = prev_model
                stab = {"fallback": True, "train_start": train_start, "train_end": train_end, "test_start": t0, "test_end": t1}
            else:
                model, stab = _relabel_and_check_stability(raw_model, prev_model, cfg)
                stab.update({"train_start": train_start, "train_end": train_end, "test_start": t0, "test_end": t1})
                if stab.get("shift_flagged"):
                    warnings.append(f"HMM state emission shift > {cfg.vol_shift_tol*100:.0f}% at test [{t0}:{t1}).")
                _HMM_FIT_CACHE[cache_key] = model

        prev_model = model
        fit_windows.append({"train_start": train_start, "train_end": train_end, "test_start": t0, "test_end": t1})

        # Causal FORWARD filtering inside [t0, t1)
        Xs_test = (X[t0:t1] - model["scaler_mean"]) / model["scaler_std"]
        log_emit = _log_gaussian_diag(Xs_test, model["means"], model["vars"])
        filt_probs, _ = _forward_log(log_emit, model["pi"], model["A"])

        # Occupancy over test window
        pred_states = np.argmax(filt_probs, axis=1)
        occ = {f"state_{k}": round(float(np.mean(pred_states == k) * 100.0), 1) for k in range(K)}
        stab["occupancy_pct"] = occ
        stability_reports.append(stab)

        # Expose regime at bar t+1 (1-bar lag so zero lookahead on bar t)
        for idx_rel in range(t1 - t0):
            target_bar = t0 + idx_rel + 1
            if target_bar < n:
                probs[target_bar] = filt_probs[idx_rel]
                regimes[target_bar] = int(pred_states[idx_rel])

    return {
        "regimes": regimes,
        "probs": probs,
        "stability_reports": stability_reports,
        "fit_windows": fit_windows,
        "warnings": warnings,
    }


def run_full_history_hmm_for_hindsight_check(df: pd.DataFrame, cfg: Optional[HMMConfig] = None) -> Dict[str, Any]:
    """NON-CAUSAL full-history HMM used ONLY for the Hindsight Comparison check (never for verdict)."""
    cfg = cfg or HMMConfig()
    n = len(df)
    if n < cfg.min_train_size:
        return {"regimes": np.full(n, -1, dtype=int), "available": False}
    X = compute_causal_hmm_features(df)
    rng = np.random.default_rng(cfg.seed)
    raw_model, _ = _fit_hmm_em(X, cfg, rng)
    if raw_model is None:
        return {"regimes": np.full(n, -1, dtype=int), "available": False}
    model, _ = _relabel_and_check_stability(raw_model, None, cfg)
    Xs = (X - model["scaler_mean"]) / model["scaler_std"]
    log_emit = _log_gaussian_diag(Xs, model["means"], model["vars"])
    filt_probs, _ = _forward_log(log_emit, model["pi"], model["A"])
    return {"regimes": np.argmax(filt_probs, axis=1), "available": True}


def attach_hmm_columns(df: pd.DataFrame, cfg: Optional[HMMConfig] = None) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Attach lagged causal df['regime'] and df['regime_prob_*'] columns without modifying input df."""
    out = df.copy()
    hmm_res = run_walk_forward_hmm(out, cfg)
    out["regime"] = hmm_res["regimes"]
    K = (cfg or HMMConfig()).n_states
    for k in range(K):
        out[f"regime_prob_{k}"] = hmm_res["probs"][:, k]
    return out, hmm_res
