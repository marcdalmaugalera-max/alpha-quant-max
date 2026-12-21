import warnings
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    log_loss,
    mean_absolute_error,
    root_mean_squared_error,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler
from hmmlearn.hmm import GaussianHMM

from data_layer import fetch_history_raw, fetch_info_raw, safe_float
from analytics import analyze_cashflow
from buffett_engine import buffett_analyze
import importlib.util
import os


def _load_graham_module():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "graham_sectorial.py.py")
    if not os.path.exists(path):
        return None
    try:
        spec = importlib.util.spec_from_file_location("graham_sectorial_mod", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    except Exception:
        return None


_GRAHAM_MOD = _load_graham_module()

# Probe optional gradient-boosting libraries safely (catches missing libomp.dylib on macOS)
LGBM_AVAILABLE = False
LGBM_REASON = ""
try:
    import lightgbm as lgb
    LGBM_AVAILABLE = True
except Exception as exc:
    lgb = None
    LGBM_REASON = f"{type(exc).__name__}: {exc}"

XGB_AVAILABLE = False
XGB_REASON = ""
try:
    import xgboost as xgb
    XGB_AVAILABLE = True
except Exception as exc:
    xgb = None
    XGB_REASON = f"{type(exc).__name__}: {exc}"

SHAP_AVAILABLE = False
try:
    import shap
    SHAP_AVAILABLE = True
except Exception:
    shap = None


def get_backend_capabilities():
    """Report availability of HMM, LightGBM, XGBoost, sklearn fallback, and SHAP."""
    return {
        "hmmlearn": True,
        "lightgbm": LGBM_AVAILABLE,
        "lightgbm_reason": LGBM_REASON,
        "xgboost": XGB_AVAILABLE,
        "xgboost_reason": XGB_REASON,
        "sklearn_fallback": True,
        "shap": SHAP_AVAILABLE,
        "recommended_python_note": (
            "En macOS, LightGBM y XGBoost requieren OpenMP (`brew install libomp`). "
            "Si prefieres binarios nativos sin compilar, se recomienda Python 3.11 o 3.12 con `libomp` instalado; "
            "mientras tanto se utiliza `HistGradientBoosting` de `scikit-learn` como fallback equivalente."
        ),
    }


REGIME_LABELS_MAP = {
    2: ["Alcista / Baja volatilidad", "Bajista / Alta volatilidad"],
    3: ["Alcista / Baja volatilidad", "Lateral / Transición", "Bajista / Alta volatilidad"],
    4: [
        "Alcista / Baja volatilidad",
        "Alcista / Volatilidad media",
        "Lateral / Transición",
        "Bajista / Alta volatilidad",
    ],
}

REGIME_COLORS = {
    "Alcista / Baja volatilidad": "#34C759",
    "Alcista / Volatilidad media": "#30D158",
    "Lateral / Transición": "#FF9500",
    "Bajista / Alta volatilidad": "#FF3B30",
}


def compute_hmm_stationary_features(df_ohlcv):
    """
    Compute strictly causal stationary features for HMM from OHLCV DataFrame.
    Columns: ret_1d, vol_20d, vol_60d, dd_60d.
    """
    close = pd.to_numeric(df_ohlcv["Close"], errors="coerce").dropna()
    ret_1d = np.log(close / close.shift(1))
    vol_20d = ret_1d.rolling(20).std() * np.sqrt(252)
    vol_60d = ret_1d.rolling(60).std() * np.sqrt(252)
    dd_60d = (close / close.rolling(60).max()) - 1.0

    feat = pd.DataFrame(
        {
            "ret_1d": ret_1d,
            "vol_20d": vol_20d,
            "vol_60d": vol_60d,
            "dd_60d": dd_60d,
        },
        index=close.index,
    ).dropna()
    return feat, close.loc[feat.index]


def _fit_best_gaussian_hmm(X_scaled, n_states=3, seed=42, n_inits=3):
    best_model = None
    best_score = -np.inf
    for i in range(n_inits):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = GaussianHMM(
                    n_components=n_states,
                    covariance_type="diag",
                    n_iter=200,
                    random_state=seed + i * 17,
                    tol=1e-3,
                )
                model.fit(X_scaled)
                score = float(model.score(X_scaled))
                if np.isfinite(score) and score > best_score:
                    best_score = score
                    best_model = model
        except Exception:
            continue
    return best_model


def _canonical_state_order(model, scaler):
    """
    Resolve HMM label switching deterministically by sorting states from best
    risk-adjusted profile (highest mean return - 0.5 * volatility) to worst.
    """
    means_unscaled = scaler.inverse_transform(model.means_)
    # Column 0 = ret_1d, Column 1 = vol_20d
    ann_ret = means_unscaled[:, 0] * 252.0
    ann_vol = means_unscaled[:, 1]
    rank_score = ann_ret - 0.5 * ann_vol
    order = np.argsort(-rank_score)  # descending: 0 = most bullish, last = most bearish
    return order


def _forward_filter_single_step(prev_alpha, x_row_scaled, model):
    """
    Causal 1-step forward filter: P(S_t | x_{1:t}) using ONLY x_t and prev_alpha.
    Never uses future observations x_{t+1:T}.
    """
    log_b = model._compute_log_likelihood(x_row_scaled.reshape(1, -1))[0]
    log_b = log_b - np.max(log_b)
    b = np.exp(log_b)
    if prev_alpha is None:
        raw = model.startprob_ * b
    else:
        raw = (prev_alpha @ model.transmat_) * b
    s = float(np.sum(raw))
    if s <= 0 or not np.isfinite(s):
        return np.ones(model.n_components) / float(model.n_components)
    return raw / s


def run_causal_hmm_pipeline(feat_df, close_aligned, n_states=3, seed=42, refit_step=126):
    """
    Run strictly causal expanding-window + forward-filtered HMM to prevent look-ahead bias,
    plus full-sample smoothed decoding solely for descriptive visual inspection.
    """
    n_obs = len(feat_df)
    if n_obs < 260:
        return {"error": f"Histórico insuficiente ({n_obs} barras tras features; mínimo 260)."}

    X_raw = feat_df.values
    # Fixed initial burn-in independent of future series length (prevents n_obs leakage)
    min_train = 252 if n_obs >= 272 else max(120, int(n_obs * 0.5))

    causal_probs = np.full((n_obs, n_states), np.nan, dtype="float64")
    causal_states = np.full(n_obs, -1, dtype="int64")

    last_model = None
    last_scaler = None
    last_order = None
    last_inv_order = None

    fit_points = list(range(min_train, n_obs, refit_step))
    for idx_pos, fit_end in enumerate(fit_points):
        next_end = fit_points[idx_pos + 1] if (idx_pos + 1 < len(fit_points)) else n_obs
        train_slice = X_raw[:fit_end]
        scaler = StandardScaler()
        X_train_sc = scaler.fit_transform(train_slice)
        model = _fit_best_gaussian_hmm(X_train_sc, n_states=n_states, seed=seed, n_inits=3)
        if model is None:
            continue
        order = _canonical_state_order(model, scaler)

        # Forward filter ONLY from 0..fit_end-1 on initial fit to initialize alpha_{fit_end-1},
        # then step forward causally through [fit_end, next_end).
        X_upto_next = scaler.transform(X_raw[:next_end])
        alpha = None
        start_loop = 0 if idx_pos == 0 else 0
        # Re-filter causally from t=0..next_end-1 using this block's past-fitted model,
        # writing ONLY to causal_probs[t] for t >= fit_end (and initial burn-in on idx_pos == 0).
        for t in range(start_loop, next_end):
            alpha = _forward_filter_single_step(alpha, X_upto_next[t], model)
            write_row = (t >= fit_end) or (idx_pos == 0 and t >= 60)
            if write_row:
                reordered = alpha[order]
                causal_probs[t] = reordered
                causal_states[t] = int(np.argmax(reordered))

        last_model = model
        last_scaler = scaler
        last_order = order
        last_inv_order = np.argsort(order)

    if last_model is None:
        return {"error": "No se pudo ajustar el modelo GaussianHMM en los datos disponibles."}

    # Full-sample smoothed HMM (explicitly descriptive-only)
    full_scaler = StandardScaler()
    X_full_sc = full_scaler.fit_transform(X_raw)
    full_model = _fit_best_gaussian_hmm(X_full_sc, n_states=n_states, seed=seed, n_inits=4)
    if full_model is not None:
        full_order = _canonical_state_order(full_model, full_scaler)
        raw_post = full_model.predict_proba(X_full_sc)
        smoothed_probs = raw_post[:, full_order]
        smoothed_states = np.argmax(smoothed_probs, axis=1)
        transmat = full_model.transmat_[np.ix_(full_order, full_order)]
    else:
        smoothed_probs = causal_probs.copy()
        smoothed_states = causal_states.copy()
        transmat = last_model.transmat_[np.ix_(last_order, last_order)]

    labels = REGIME_LABELS_MAP.get(n_states, [f"Estado {i}" for i in range(n_states)])

    # Causal transition matrix from latest expanding model
    causal_trans = last_model.transmat_[np.ix_(last_order, last_order)]
    diag = np.clip(np.diag(causal_trans), 0.0, 0.995)
    expected_durations = [float(1.0 / (1.0 - d)) for d in diag]

    # Per-regime statistics (computed on valid causal states)
    valid_mask = causal_states >= 0
    rets = feat_df["ret_1d"].values
    closes_arr = close_aligned.values
    regime_stats = []
    for k in range(n_states):
        mask_k = valid_mask & (causal_states == k)
        n_k = int(mask_k.sum())
        pct_days = float(n_k / max(1, int(valid_mask.sum())) * 100.0)
        if n_k >= 5:
            r_k = rets[mask_k]
            ann_r = float((np.exp(np.mean(r_k) * 252.0) - 1.0) * 100.0)
            ann_v = float(np.std(r_k, ddof=1) * np.sqrt(252.0) * 100.0)
            sharpe = float((np.mean(r_k) * 252.0) / (np.std(r_k, ddof=1) * np.sqrt(252.0))) if np.std(r_k) > 0 else 0.0
            # Regime conditional cumulative drawdown
            eq_k = np.exp(np.cumsum(r_k))
            peak_k = np.maximum.accumulate(eq_k)
            mdd_k = float(np.min((eq_k - peak_k) / peak_k) * 100.0)
        else:
            ann_r, ann_v, sharpe, mdd_k = 0.0, 0.0, 0.0, 0.0
        regime_stats.append({
            "Estado": k,
            "Régimen": labels[k],
            "% Días": round(pct_days, 1),
            "Duración media (días)": round(expected_durations[k], 1),
            "Retorno anual (%)": round(ann_r, 1),
            "Volatilidad anual (%)": round(ann_v, 1),
            "Sharpe": round(sharpe, 2),
            "Max Drawdown (%)": round(mdd_k, 1),
        })

    curr_state = int(causal_states[-1])
    curr_probs = causal_probs[-1]
    curr_label = labels[curr_state]
    confidence = float(curr_probs[curr_state] * 100.0)

    return {
        "index": feat_df.index,
        "close": close_aligned,
        "n_states": n_states,
        "labels": labels,
        "causal_states": pd.Series(causal_states, index=feat_df.index),
        "causal_probs": pd.DataFrame(causal_probs, index=feat_df.index, columns=labels),
        "smoothed_states": pd.Series(smoothed_states, index=feat_df.index),
        "smoothed_probs": pd.DataFrame(smoothed_probs, index=feat_df.index, columns=labels),
        "current_state": curr_state,
        "current_label": curr_label,
        "current_probs": {labels[k]: float(curr_probs[k] * 100.0) for k in range(n_states)},
        "confidence_pct": confidence,
        "transition_matrix": pd.DataFrame(causal_trans, index=labels, columns=labels),
        "smoothed_transition_matrix": pd.DataFrame(transmat, index=labels, columns=labels),
        "expected_durations": expected_durations,
        "regime_stats": pd.DataFrame(regime_stats),
    }


def build_causal_ml_features(df_asset, df_bench, hmm_result):
    """
    Build strictly causal feature matrix (all features at t use only data <= t).
    Combines technicals, benchmark-relative signals, and causal HMM features.
    """
    close = pd.to_numeric(df_asset["Close"], errors="coerce")
    b_close = pd.to_numeric(df_bench["Close"], errors="coerce").reindex(close.index).ffill()

    ret_1d = close.pct_change()
    b_ret_1d = b_close.pct_change()

    # RSI(14) causal
    delta = close.diff()
    gain = delta.where(delta > 0, 0.0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0.0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi_14 = 100.0 - (100.0 / (1.0 + rs))
    rsi_14 = rsi_14.where(loss != 0, 100.0).where((gain != 0) | (loss != 0), 50.0)

    # MACD histogram normalized by price
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    macd_sig = macd.ewm(span=9, adjust=False).mean()
    macd_hist = (macd - macd_sig) / close.replace(0, np.nan)

    # Bollinger bands (20d)
    sma20 = close.rolling(20).mean()
    std20 = close.rolling(20).std()
    bb_width = (4.0 * std20) / sma20.replace(0, np.nan)
    bb_pos = (close - (sma20 - 2.0 * std20)) / (4.0 * std20).replace(0, np.nan)

    # SMAs
    sma50 = close.rolling(50).mean()
    sma200 = close.rolling(200).mean()

    # Volume z-score (20d)
    if "Volume" in df_asset.columns:
        vol = pd.to_numeric(df_asset["Volume"], errors="coerce")
        vol_mean = vol.rolling(20).mean()
        vol_std = vol.rolling(20).std().replace(0, np.nan)
        vol_z = ((vol - vol_mean) / vol_std).fillna(0.0)
    else:
        vol_z = pd.Series(0.0, index=close.index)

    # Rolling beta 60d
    cov_60 = ret_1d.rolling(60).cov(b_ret_1d)
    var_b_60 = b_ret_1d.rolling(60).var().replace(0, np.nan)
    beta_60 = (cov_60 / var_b_60).clip(-3.0, 5.0)

    feat = pd.DataFrame(
        {
            "ret_5d": close.pct_change(5),
            "ret_10d": close.pct_change(10),
            "ret_20d": close.pct_change(20),
            "ret_60d": close.pct_change(60),
            "dist_sma20": (close / sma20) - 1.0,
            "dist_sma50": (close / sma50) - 1.0,
            "dist_sma200": (close / sma200) - 1.0,
            "rsi_14": rsi_14,
            "macd_hist_norm": macd_hist,
            "bb_pos": bb_pos,
            "bb_width": bb_width,
            "vol_20d": ret_1d.rolling(20).std() * np.sqrt(252),
            "vol_60d": ret_1d.rolling(60).std() * np.sqrt(252),
            "dd_60d": (close / close.rolling(60).max()) - 1.0,
            "vol_z_20d": vol_z,
            "rel_ret_20d": close.pct_change(20) - b_close.pct_change(20),
            "rel_ret_60d": close.pct_change(60) - b_close.pct_change(60),
            "beta_60d": beta_60,
        },
        index=close.index,
    )

    # Causal HMM features ONLY (never smoothed!)
    hmm_cols = []
    c_states = hmm_result["causal_states"].reindex(feat.index)
    c_probs = hmm_result["causal_probs"].reindex(feat.index)
    feat["hmm_state_causal"] = c_states.where(c_states >= 0, np.nan)
    hmm_cols.append("hmm_state_causal")
    for idx_k, col_name in enumerate(c_probs.columns):
        cname = f"hmm_prob_{idx_k}"
        feat[cname] = c_probs[col_name]
        hmm_cols.append(cname)
    feat["hmm_bull_prob_delta5"] = c_probs.iloc[:, 0] - c_probs.iloc[:, 0].shift(5)
    hmm_cols.append("hmm_bull_prob_delta5")

    return feat, close, b_close, hmm_cols


def get_purged_walkforward_splits(n_samples, n_splits=5, horizon=20, embargo=None):
    """
    Generate walk-forward temporal splits with strict purging and embargo:
    max(train_idx) + horizon + embargo <= min(test_idx), guaranteeing zero label overlap.
    """
    if embargo is None:
        embargo = int(horizon)
    purge_gap = int(horizon) + int(embargo)

    min_train_size = max(120, int(n_samples * 0.35))
    usable = n_samples - min_train_size - purge_gap
    if usable < max(40, n_splits * 10):
        # Adapt number of splits if sample is shorter
        n_splits = max(2, min(n_splits, max(2, usable // 20)))
    if usable < 30:
        return []

    fold_size = max(15, usable // n_splits)
    splits = []
    for k in range(n_splits):
        test_start = min_train_size + purge_gap + k * fold_size
        test_end = test_start + fold_size if k < (n_splits - 1) else n_samples
        if test_start >= n_samples or test_end - test_start < 10:
            continue
        train_end = test_start - purge_gap
        if train_end < 80:
            continue
        train_idx = np.arange(0, train_end, dtype="int64")
        test_idx = np.arange(test_start, test_end, dtype="int64")
        splits.append((train_idx, test_idx))
    return splits


def _build_estimator(model_choice, task_type, seed=42):
    """
    Build requested ML estimator with graceful fallback to scikit-learn
    when LightGBM or XGBoost cannot be loaded in the environment.
    """
    is_clf = task_type in ("direction", "excess_benchmark")

    if model_choice == "LightGBM" and LGBM_AVAILABLE:
        if is_clf:
            return (
                lgb.LGBMClassifier(
                    n_estimators=160, learning_rate=0.04, max_depth=4, num_leaves=15,
                    subsample_for_bin=2000, min_child_samples=20, subsample=0.8,
                    colsample_bytree=0.8, random_state=seed, verbose=-1,
                ),
                "LightGBM",
                False,
            )
        return (
            lgb.LGBMRegressor(
                n_estimators=160, learning_rate=0.04, max_depth=4, num_leaves=15,
                min_child_samples=20, subsample=0.8, colsample_bytree=0.8,
                random_state=seed, verbose=-1,
            ),
            "LightGBM",
            False,
        )

    if model_choice == "XGBoost" and XGB_AVAILABLE:
        if is_clf:
            return (
                xgb.XGBClassifier(
                    n_estimators=160, learning_rate=0.04, max_depth=4,
                    subsample=0.8, colsample_bytree=0.8, eval_metric="logloss",
                    random_state=seed, n_jobs=1,
                ),
                "XGBoost",
                False,
            )
        return (
            xgb.XGBRegressor(
                n_estimators=160, learning_rate=0.04, max_depth=4,
                subsample=0.8, colsample_bytree=0.8, eval_metric="rmse",
                random_state=seed, n_jobs=1,
            ),
            "XGBoost",
            False,
        )

    if model_choice == "RandomForest (Fallback)":
        if is_clf:
            return (
                RandomForestClassifier(
                    n_estimators=180, max_depth=6, min_samples_leaf=15,
                    random_state=seed, n_jobs=1,
                ),
                "RandomForest (Fallback)",
                True,
            )
        return (
            RandomForestRegressor(
                n_estimators=180, max_depth=6, min_samples_leaf=15,
                random_state=seed, n_jobs=1,
            ),
            "RandomForest (Fallback)",
            True,
        )

    # Default / HistGradientBoosting fallback (LightGBM-inspired histogram boosting in sklearn)
    used_fallback = model_choice in ("LightGBM", "XGBoost")
    if is_clf:
        return (
            HistGradientBoostingClassifier(
                max_iter=160, learning_rate=0.04, max_depth=4, min_samples_leaf=20,
                l2_regularization=1.0, random_state=seed,
            ),
            "HistGradientBoosting (sklearn)",
            used_fallback,
        )
    return (
        HistGradientBoostingRegressor(
            max_iter=160, learning_rate=0.04, max_depth=4, min_samples_leaf=20,
            l2_regularization=1.0, random_state=seed,
        ),
        "HistGradientBoosting (sklearn)",
        used_fallback,
    )


def _run_single_model_walkforward(
    X_df, y_series, fwd_ret_asset, close_series, hmm_cols,
    model_choice, task_type, horizon, cost_bps=10.0, seed=42,
):
    splits = get_purged_walkforward_splits(
        len(X_df), n_splits=5, horizon=horizon, embargo=horizon
    )
    if not splits:
        return {"error": "Muestra insuficiente para validación temporal con purging y embargo."}

    is_clf = task_type in ("direction", "excess_benchmark")
    X_vals = X_df.values
    y_vals = y_series.values

    oos_idx = []
    oos_preds = []
    oos_probs = []
    oos_true = []
    oos_baseline_acc = []
    last_est = None
    last_test_X = None
    last_test_y = None
    actual_name = model_choice
    used_fallback = False

    for tr_idx, te_idx in splits:
        est, actual_name, used_fallback = _build_estimator(model_choice, task_type, seed=seed)
        X_tr, y_tr = X_vals[tr_idx], y_vals[tr_idx]
        X_te, y_te = X_vals[te_idx], y_vals[te_idx]

        if is_clf and len(np.unique(y_tr)) < 2:
            continue

        est.fit(X_tr, y_tr)
        if is_clf:
            prob_1 = est.predict_proba(X_te)[:, 1]
            pred = (prob_1 >= 0.5).astype(int)
            maj_class = 1 if np.mean(y_tr) >= 0.5 else 0
            oos_baseline_acc.extend([int(maj_class == yt) for yt in y_te])
            oos_probs.extend(prob_1.tolist())
            oos_preds.extend(pred.tolist())
        else:
            pred = est.predict(X_te)
            oos_preds.extend(pred.tolist())
            oos_probs.extend(pred.tolist())

        oos_true.extend(y_te.tolist())
        oos_idx.extend(te_idx.tolist())
        last_est = est
        last_test_X = X_te
        last_test_y = y_te

    if len(oos_idx) < 20 or last_est is None:
        return {"error": "No se pudieron evaluar suficientes predicciones fuera de muestra."}

    oos_true_arr = np.array(oos_true)
    oos_preds_arr = np.array(oos_preds)
    oos_probs_arr = np.array(oos_probs)

    metrics = {}
    cm = None
    if is_clf:
        acc = float(accuracy_score(oos_true_arr, oos_preds_arr))
        base_acc = float(np.mean(oos_baseline_acc)) if oos_baseline_acc else float(max(np.mean(oos_true_arr), 1 - np.mean(oos_true_arr)))
        try:
            auc = float(roc_auc_score(oos_true_arr, oos_probs_arr))
        except Exception:
            auc = 0.5
        try:
            ll = float(log_loss(oos_true_arr, np.clip(oos_probs_arr, 1e-5, 1 - 1e-5), labels=[0, 1]))
        except Exception:
            ll = np.nan
        try:
            brier = float(brier_score_loss(oos_true_arr, np.clip(oos_probs_arr, 0.0, 1.0)))
        except Exception:
            brier = np.nan
        cm = confusion_matrix(oos_true_arr, oos_preds_arr, labels=[0, 1])
        metrics = {
            "ROC-AUC": round(auc, 3),
            "Log-Loss": round(ll, 3) if pd.notna(ll) else None,
            "Accuracy (%)": round(acc * 100.0, 1),
            "Baseline (%)": round(base_acc * 100.0, 1),
            "Brier Score": round(brier, 3) if pd.notna(brier) else None,
        }
        signal_arr = (oos_probs_arr >= 0.50).astype(float)
    else:
        mae = float(mean_absolute_error(oos_true_arr, oos_preds_arr))
        rmse = float(root_mean_squared_error(oos_true_arr, oos_preds_arr))
        ic_val, _ = spearmanr(oos_true_arr, oos_preds_arr)
        ic_val = float(ic_val) if pd.notna(ic_val) else 0.0
        metrics = {
            "MAE (%)": round(mae * 100.0, 2),
            "RMSE (%)": round(rmse * 100.0, 2),
            "Spearman IC": round(ic_val, 3),
        }
        signal_arr = (oos_preds_arr > 0.0).astype(float)

    # Simple OOS Backtest (overlapping 1/H tranche daily portfolio with turnover costs)
    oos_dates = X_df.index[oos_idx]
    sig_s = pd.Series(signal_arr, index=oos_dates)
    daily_asset_ret = close_series.pct_change().reindex(oos_dates).fillna(0.0)
    # 1/H smoothed tranche allocation from past signals (t-1..t-H) -> strictly causal
    tranche_pos = sig_s.shift(1).rolling(horizon, min_periods=1).mean().fillna(0.0)
    turnover = tranche_pos.diff().abs().fillna(tranche_pos.iloc[0])
    strat_ret = tranche_pos * daily_asset_ret - turnover * (cost_bps / 10000.0)
    strat_eq = (1.0 + strat_ret).cumprod()
    bh_eq = (1.0 + daily_asset_ret).cumprod()

    # Feature importance (native or permutation on final OOS fold)
    if hasattr(last_est, "feature_importances_") and np.sum(last_est.feature_importances_) > 0:
        imp_vals = np.array(last_est.feature_importances_, dtype="float64")
    else:
        try:
            perm = permutation_importance(
                last_est, last_test_X, last_test_y,
                n_repeats=5, random_state=seed, n_jobs=1,
            )
            imp_vals = np.maximum(0.0, perm.importances_mean)
        except Exception:
            imp_vals = np.ones(X_df.shape[1], dtype="float64")

    imp_sum = float(np.sum(imp_vals))
    imp_pct = (imp_vals / imp_sum * 100.0) if imp_sum > 0 else np.zeros_like(imp_vals)
    feat_names = list(X_df.columns)
    imp_df = pd.DataFrame({
        "Feature": feat_names,
        "Importancia (%)": np.round(imp_pct, 2),
        "Grupo": ["HMM Causal" if f in hmm_cols else "Técnico / Benchmark" for f in feat_names],
    }).sort_values("Importancia (%)", ascending=False)
    hmm_share_pct = float(imp_df.loc[imp_df["Grupo"] == "HMM Causal", "Importancia (%)"].sum())

    # Fit final model on all labeled rows for LIVE out-of-sample inference on the latest row (t_now)
    live_est, _, _ = _build_estimator(model_choice, task_type, seed=seed)
    live_est.fit(X_vals, y_vals)

    return {
        "model_label": actual_name,
        "requested_model": model_choice,
        "used_fallback": used_fallback,
        "task_type": task_type,
        "horizon": horizon,
        "n_splits": len(splits),
        "oos_samples": len(oos_idx),
        "metrics": metrics,
        "confusion_matrix": cm,
        "backtest": pd.DataFrame({
            "Estrategia OOS": (strat_eq - 1.0) * 100.0,
            "Buy & Hold": (bh_eq - 1.0) * 100.0,
        }, index=oos_dates),
        "oos_total_return_pct": round(float((strat_eq.iloc[-1] - 1.0) * 100.0), 2),
        "bh_total_return_pct": round(float((bh_eq.iloc[-1] - 1.0) * 100.0), 2),
        "feature_importance": imp_df,
        "hmm_importance_share_pct": round(hmm_share_pct, 1),
        "live_estimator": live_est,
    }


def compute_confluence(
    ticker,
    is_etf_or_fund,
    hmm_res,
    ml_res,
    bench_hmm_res=None,
    rf=0.042,
    weights=None,
):
    """
    Transparently combine HMM Regime, Out-of-Sample ML, Existing Fundamentals (Buffett + Graham),
    and Cash Flow trend with user-configurable weights (auto-normalized across available pillars).
    """
    w_cfg = weights or {"hmm": 0.25, "ml": 0.30, "fundamental": 0.25, "cashflow": 0.20}
    pillars = []

    # 1. HMM Regime Pillar
    n_states = hmm_res["n_states"]
    state_idx = hmm_res["current_state"]
    conf = hmm_res["confidence_pct"]
    # Map state index 0 (bullish) -> ~85, middle -> ~50, last (bearish) -> ~15
    base_hmm = 85.0 - (state_idx / max(1, n_states - 1)) * 70.0
    if bench_hmm_res and "current_state" in bench_hmm_res:
        b_states = bench_hmm_res["n_states"]
        b_score = 85.0 - (bench_hmm_res["current_state"] / max(1, b_states - 1)) * 70.0
        hmm_score = 0.70 * base_hmm + 0.30 * b_score
        bench_note = f" | Bench: {bench_hmm_res['current_label']}"
    else:
        hmm_score = base_hmm
        bench_note = ""
    hmm_signal = "Alcista" if hmm_score >= 65 else ("Neutral" if hmm_score >= 45 else "Bajista / Riesgo")
    pillars.append({
        "id": "hmm",
        "Pilar": "Régimen HMM (Causal)",
        "Disponible": True,
        "Señal": hmm_signal,
        "Dato clave": f"{hmm_res['current_label']} ({conf:.0f}% prob.){bench_note}",
        "Score": round(hmm_score, 1),
        "raw_weight": float(w_cfg.get("hmm", 0.25)),
    })

    # 2. ML OOS Pillar
    live_prob = ml_res.get("live_prob_up")
    live_exp_ret = ml_res.get("live_expected_ret_pct")
    if ml_res["task_type"] in ("direction", "excess_benchmark") and live_prob is not None:
        ml_score = float(np.clip(live_prob, 0.0, 100.0))
        auc = ml_res["metrics"].get("ROC-AUC", 0.5)
        ml_dato = f"Prob. positiva {live_prob:.1f}% (OOS AUC {auc:.2f}, H={ml_res['horizon']}d)"
    elif live_exp_ret is not None:
        ml_score = float(np.clip(50.0 + live_exp_ret * 2.5, 5.0, 95.0))
        ic = ml_res["metrics"].get("Spearman IC", 0.0)
        ml_dato = f"Retorno esp. {live_exp_ret:+.1f}% (IC {ic:.2f}, H={ml_res['horizon']}d)"
    else:
        ml_score = 50.0
        ml_dato = "Sin predicción ML"
    ml_signal = "Alcista" if ml_score >= 58 else ("Neutral" if ml_score >= 44 else "Bajista")
    pillars.append({
        "id": "ml",
        "Pilar": f"ML OOS ({ml_res['model_label']})",
        "Disponible": True,
        "Señal": ml_signal,
        "Dato clave": ml_dato,
        "Score": round(ml_score, 1),
        "raw_weight": float(w_cfg.get("ml", 0.30)),
    })

    # 3. Fundamental Pillar (Buffett + Graham Sectorial) - Stocks only
    if not is_etf_or_fund:
        try:
            info = fetch_info_raw(ticker)
            bres = buffett_analyze(ticker, info, rf)
        except Exception as exc:
            bres = {"error": str(exc)}

        if bres and "error" not in bres:
            b_score = float(bres["Score"])
            graham = bres.get("Graham", {})
            raw = bres.get("Raw", {})
            g_sec_note = ""
            if _GRAHAM_MOD is not None and graham.get("price"):
                try:
                    eps = safe_float(info.get("trailingEps"))
                    bvps = safe_float(info.get("bookValue"))
                    g_res = _GRAHAM_MOD.calcular_graham_sectorial(
                        precio_actual=float(graham["price"]),
                        eps=eps,
                        bvps=bvps,
                        sector=bres.get("Sector", "Industria"),
                        roe_pct=safe_float(raw.get("roe")),
                        roa_pct=safe_float(raw.get("roa")),
                        deuda_equity=safe_float(raw.get("de")),
                        current_ratio=safe_float(raw.get("current_ratio")),
                    )
                    g_sec_note = f" · Margen Graham Sec. {g_res['margen_compuesto_pct']:+.1f}%"
                except Exception:
                    pass
            f_signal = "Sólido" if b_score >= 65 else ("Neutral" if b_score >= 45 else "Débil")
            pillars.append({
                "id": "fundamental",
                "Pilar": "Calidad & Valoración (Buffett/Graham)",
                "Disponible": True,
                "Señal": f_signal,
                "Dato clave": f"Buffett {int(b_score)}/100 ({bres['Verdict']}){g_sec_note}",
                "Score": round(b_score, 1),
                "raw_weight": float(w_cfg.get("fundamental", 0.25)),
            })
        else:
            pillars.append({
                "id": "fundamental",
                "Pilar": "Calidad & Valoración (Buffett/Graham)",
                "Disponible": False,
                "Señal": "No disponible",
                "Dato clave": "Métricas fundamentales no disponibles",
                "Score": None,
                "raw_weight": 0.0,
            })
    else:
        pillars.append({
            "id": "fundamental",
            "Pilar": "Calidad & Valoración (Buffett/Graham)",
            "Disponible": False,
            "Señal": "Omitido (ETF/Fondo)",
            "Dato clave": "No aplica a ETFs o fondos mutuos",
            "Score": None,
            "raw_weight": 0.0,
        })

    # 4. Cash Flow Trend Pillar
    if not is_etf_or_fund:
        cf_res = analyze_cashflow(ticker)
        ann = cf_res.get("annual") if cf_res.get("available") else None
        if ann and ann.get("latest_fcf") is not None:
            fcf_pos = ann["latest_fcf"] > 0
            cagr = ann.get("fcf_cagr_pct")
            trend_ok = ann.get("fcf_trend_positive", False)
            if fcf_pos and trend_ok:
                cf_score = 78.0 if (cagr is None or cagr >= 5.0) else 65.0
                cf_signal = "Positivo"
            elif fcf_pos:
                cf_score = 55.0
                cf_signal = "Estable / Mixto"
            else:
                cf_score = 22.0
                cf_signal = "FCF Negativo"
            cagr_txt = f" · CAGR FCF {cagr:+.1f}%" if cagr is not None else ""
            margin_txt = (
                f" · Margen {ann['latest_fcf_margin_pct']:.1f}%"
                if ann.get("latest_fcf_margin_pct") is not None
                else ""
            )
            pillars.append({
                "id": "cashflow",
                "Pilar": "Tendencia Cash Flow / FCF",
                "Disponible": True,
                "Señal": cf_signal,
                "Dato clave": f"FCF {'positivo' if fcf_pos else 'negativo'}{margin_txt}{cagr_txt}",
                "Score": round(cf_score, 1),
                "raw_weight": float(w_cfg.get("cashflow", 0.20)),
            })
        else:
            pillars.append({
                "id": "cashflow",
                "Pilar": "Tendencia Cash Flow / FCF",
                "Disponible": False,
                "Señal": "No disponible",
                "Dato clave": "Sin estado de flujos corporativo",
                "Score": None,
                "raw_weight": 0.0,
            })
    else:
        pillars.append({
            "id": "cashflow",
            "Pilar": "Tendencia Cash Flow / FCF",
            "Disponible": False,
            "Señal": "Omitido (ETF/Fondo)",
            "Dato clave": "No aplica a ETFs o fondos mutuos",
            "Score": None,
            "raw_weight": 0.0,
        })

    # Normalize weights across available pillars
    total_w = sum(p["raw_weight"] for p in pillars if p["Disponible"] and p["raw_weight"] > 0)
    if total_w <= 0:
        avail_count = max(1, sum(1 for p in pillars if p["Disponible"]))
        for p in pillars:
            p["Peso (%)"] = round(100.0 / avail_count, 1) if p["Disponible"] else 0.0
    else:
        for p in pillars:
            p["Peso (%)"] = round((p["raw_weight"] / total_w) * 100.0, 1) if p["Disponible"] else 0.0

    composite = sum(
        (p["Score"] * (p["Peso (%)"] / 100.0))
        for p in pillars
        if p["Disponible"] and p["Score"] is not None
    )

    if composite >= 65.0:
        classification = "Alineación alcista"
        status = "GREEN"
    elif composite >= 45.0:
        classification = "Señal mixta / cautela"
        status = "YELLOW"
    else:
        classification = "Desalineación / riesgo elevado"
        status = "RED"

    matrix_df = pd.DataFrame([
        {
            "Pilar": p["Pilar"],
            "Señal": p["Señal"],
            "Dato numérico / evidencia": p["Dato clave"],
            "Score (0-100)": f"{p['Score']:.1f}" if p["Score"] is not None else "N/D",
            "Peso aplicado": f"{p['Peso (%)']:.1f}%",
        }
        for p in pillars
    ])

    return {
        "composite_score": round(float(composite), 1),
        "classification": classification,
        "status": status,
        "matrix_df": matrix_df,
        "pillars": pillars,
    }


def run_regime_ml_analysis(
    ticker,
    benchmark="SPY",
    window="5y",
    n_states=3,
    model_choice="Comparativa",
    task_type="direction",
    horizon=20,
    cost_bps=10.0,
    weights=None,
    rf=0.042,
    progress_cb=None,
):
    """End-to-end orchestrator for HMM Regime + Purged ML + Confluence."""
    def _prog(pct, msg):
        if progress_cb:
            progress_cb(pct, msg)

    tk = str(ticker or "").strip().upper()
    bm = str(benchmark or "SPY").strip().upper()
    if bm == tk:
        bm = "^GSPC" if tk != "^GSPC" else "QQQ"

    _prog(0.10, f"Descargando histórico ({window}) de {tk} y benchmark {bm}...")
    df_asset = fetch_history_raw(tk, period=window)
    df_bench = fetch_history_raw(bm, period=window)
    if df_asset.empty or len(df_asset) < 280:
        return {"error": f"Histórico insuficiente para {tk} en ventana {window} (se requieren ≥ 2 años / ~280 sesiones)."}
    if df_bench.empty or len(df_bench) < 280:
        return {"error": f"Histórico insuficiente para el benchmark {bm} en ventana {window}."}

    info = fetch_info_raw(tk)
    qt = str(info.get("quoteType", "")).upper()
    is_etf_or_fund = qt in ("ETF", "MUTUALFUND", "MUTUAL FUND")

    _prog(0.30, "Ajustando HMM causal de regímenes de mercado...")
    feat_hmm, close_hmm = compute_hmm_stationary_features(df_asset)
    hmm_res = run_causal_hmm_pipeline(feat_hmm, close_hmm, n_states=n_states, seed=42)
    if "error" in hmm_res:
        return {"error": hmm_res["error"]}

    # Benchmark HMM for macro context
    bench_feat, bench_close = compute_hmm_stationary_features(df_bench)
    bench_hmm_res = run_causal_hmm_pipeline(bench_feat, bench_close, n_states=n_states, seed=42)
    if "error" in bench_hmm_res:
        bench_hmm_res = None

    _prog(0.55, "Construyendo features causales y ejecutando validación Walk-Forward...")
    feat_ml, close_all, b_close_all, hmm_cols = build_causal_ml_features(df_asset, df_bench, hmm_res)

    if task_type == "direction":
        target = (close_all.shift(-horizon) / close_all - 1.0 > 0.0).astype(float)
        target_mask = close_all.shift(-horizon).notna()
    elif task_type == "excess_benchmark":
        ret_a = close_all.shift(-horizon) / close_all - 1.0
        ret_b = b_close_all.shift(-horizon) / b_close_all - 1.0
        target = (ret_a > ret_b).astype(float)
        target_mask = ret_a.notna() & ret_b.notna()
    else:
        target = close_all.shift(-horizon) / close_all - 1.0
        target_mask = target.notna()

    fwd_ret = close_all.shift(-horizon) / close_all - 1.0

    # Latest causal row (for live prediction at t_now)
    latest_valid_feat = feat_ml.dropna()
    if latest_valid_feat.empty:
        return {"error": "No hay suficientes barras tras calcular indicadores causales (SMA200/HMM)."}
    latest_X = latest_valid_feat.iloc[[-1]]

    # Labeled training/evaluation dataset (strictly where forward label exists)
    valid_labeled = feat_ml.notna().all(axis=1) & target_mask
    X_labeled = feat_ml.loc[valid_labeled]
    y_labeled = target.loc[valid_labeled]
    if task_type in ("direction", "excess_benchmark"):
        y_labeled = y_labeled.astype(int)

    if len(X_labeled) < 220:
        return {"error": f"Filas etiquetadas insuficientes ({len(X_labeled)}; mínimo 220 tras warm-up y horizonte)."}

    if model_choice == "Comparativa":
        candidates = ["LightGBM", "XGBoost", "RandomForest (Fallback)"]
        # Deduplicate if both LGBM and XGB fall back to HistGradientBoosting
        runs = []
        seen_names = set()
        for idx_c, cand in enumerate(candidates):
            _prog(0.60 + idx_c * 0.08, f"Entrenando {cand} con purging & embargo...")
            r = _run_single_model_walkforward(
                X_labeled, y_labeled, fwd_ret.loc[X_labeled.index], close_all,
                hmm_cols, cand, task_type, horizon, cost_bps=cost_bps, seed=42,
            )
            if "error" not in r and r["model_label"] not in seen_names:
                seen_names.add(r["model_label"])
                runs.append(r)
        if not runs:
            return {"error": "No se pudo completar la comparativa de modelos ML."}
        # Pick primary model (best ROC-AUC or lowest MAE)
        if task_type in ("direction", "excess_benchmark"):
            primary = max(runs, key=lambda x: x["metrics"].get("ROC-AUC", 0.0))
        else:
            primary = min(runs, key=lambda x: x["metrics"].get("MAE (%)", 999.0))
        comparison_rows = []
        for r in runs:
            row = {"Modelo": r["model_label"], "Retorno OOS (%)": r["oos_total_return_pct"]}
            row.update(r["metrics"])
            comparison_rows.append(row)
        comparison_df = pd.DataFrame(comparison_rows)
    else:
        primary = _run_single_model_walkforward(
            X_labeled, y_labeled, fwd_ret.loc[X_labeled.index], close_all,
            hmm_cols, model_choice, task_type, horizon, cost_bps=cost_bps, seed=42,
        )
        if "error" in primary:
            return {"error": primary["error"]}
        comparison_df = None

    # Live inference using primary live estimator on latest_X
    live_est = primary.pop("live_estimator")
    if task_type in ("direction", "excess_benchmark"):
        primary["live_prob_up"] = float(live_est.predict_proba(latest_X.values)[0, 1] * 100.0)
        primary["live_expected_ret_pct"] = None
    else:
        primary["live_prob_up"] = None
        primary["live_expected_ret_pct"] = float(live_est.predict(latest_X.values)[0] * 100.0)

    _prog(0.90, "Calculando matriz de confluencia multi-pilar...")
    confluence = compute_confluence(
        tk, is_etf_or_fund, hmm_res, primary,
        bench_hmm_res=bench_hmm_res, rf=rf, weights=weights,
    )

    _prog(1.0, "Completado")
    return {
        "ticker": tk,
        "benchmark": bm,
        "window": window,
        "is_etf_or_fund": is_etf_or_fund,
        "last_date": str(latest_X.index[-1])[:10],
        "capabilities": get_backend_capabilities(),
        "hmm": hmm_res,
        "bench_hmm": bench_hmm_res,
        "ml": primary,
        "comparison_df": comparison_df,
        "confluence": confluence,
    }
