"""
=============================================================================
National Quant Finance Olympiad 2026 — solution.py 
=============================================================================
STRATEGY OVERVIEW (5-layer pipeline):
  1. Put-Call Parity          — exact mirror fills
  2. Same-date Anchor Spread  — use test-set known IVs on same date/maturity
  3. SVI Smile Interpolation  — parametric total-variance fit per slice
  4. XGBoost Residual Model   — learn correction to SVI prior (not raw IV)
  5. Arbitrage Enforcement    — calendar + butterfly in total-variance space

  - Deep OTM features for extreme moneyness
  - Final aggressive PCP enforcement pass
  - Improved docstrings and code documentation
  - Configuration class for better maintainability
=============================================================================
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.interpolate import PchipInterpolator
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
import xgboost as xgb
import lightgbm as lgb
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional, Set

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Config:
    """Configuration for the IV prediction pipeline"""
    maturities: List[str] = field(default_factory=lambda: ["1M", "2M", "3M", "6M"])
    tau_map: Dict[str, float] = field(default_factory=lambda: {
        "1M": 30/252, "2M": 60/252, "3M": 91/252, "6M": 182/252
    })
    mat_order: Dict[str, int] = field(default_factory=lambda: {
        "1M": 0, "2M": 1, "3M": 2, "6M": 3
    })
    svi_bounds: List[Tuple[float, float]] = field(default_factory=lambda: [
        (1e-6, 0.5),   # a: level
        (1e-4, 0.4),   # b: wings
        (-0.7, 0.7),   # rho: skew
        (-0.5, 0.5),   # m: centre shift
        (0.02, 0.5),   # sigma: curvature
    ])
    n_folds_cv: int = 4
    random_seed: int = 42
    anchor_neighbors: int = 4
    butterfly_threshold: float = -1e-4

config = Config()

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 0 — CONSTANTS & DATA LOAD
# ─────────────────────────────────────────────────────────────────────────────

MATURITIES = config.maturities
TAU_MAP = config.tau_map
MAT_ORDER = config.mat_order

print("=" * 70)
print("NQFO 2026 — Full Pipeline Solution (Enhanced)")
print("=" * 70)

train = pd.read_csv("train.csv", parse_dates=["date"])
test = pd.read_csv("test.csv", parse_dates=["date"])
sample = pd.read_csv("sample_submission.csv")

test_known = test[test["iv_observed"].notna()].copy()
test_unknown = test[test["iv_observed"].isna()].copy().reset_index(drop=True)

# Merge train + known test IVs — these are our ground-truth anchors
all_known = pd.concat([train, test_known], ignore_index=True).copy()

print(f"\n  Train rows           : {len(train):,}")
print(f"  Test known IVs       : {len(test_known):,}")
print(f"  Test rows to predict : {len(test_unknown):,}\n")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1 — TOTAL-VARIANCE HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def iv_to_w(iv_pct: np.ndarray, tau: np.ndarray) -> np.ndarray:
    """
    Convert implied volatility (%) to total variance.
    
    Parameters
    ----------
    iv_pct : np.ndarray
        Implied volatility in percentage (e.g., 20.0 = 20%)
    tau : np.ndarray
        Time to maturity in years
    
    Returns
    -------
    np.ndarray
        Total variance w = (IV/100)² × τ
    """
    return (np.asarray(iv_pct) / 100.0) ** 2 * np.asarray(tau)


def w_to_iv(w: np.ndarray, tau: np.ndarray, floor_pct: float = 5.0) -> np.ndarray:
    """
    Convert total variance to implied volatility (%).
    
    Parameters
    ----------
    w : np.ndarray
        Total variance
    tau : np.ndarray
        Time to maturity in years
    floor_pct : float
        Minimum IV value (prevents negative/zero IVs)
    
    Returns
    -------
    np.ndarray
        Implied volatility in percentage
    """
    iv = np.sqrt(np.maximum(w, 0.0) / np.maximum(tau, 1e-9)) * 100.0
    return np.maximum(iv, floor_pct)


# Add total-variance columns to all datasets
for df in [train, test_known, all_known]:
    df["w_obs"] = iv_to_w(df["iv_observed"], df["tau"])

global_median_iv = float(all_known["iv_observed"].median())
global_median_w = float(iv_to_w(global_median_iv, 91/252))

# Per-maturity observed w bounds
w_bounds = {}
for mat in MATURITIES:
    vals = all_known[all_known["maturity_label"] == mat]["w_obs"].dropna()
    w_bounds[mat] = (vals.quantile(0.001), vals.quantile(0.999) * 1.25)

print(f"  Global median IV : {global_median_iv:.2f}%")
print(f"  Global median w  : {global_median_w:.6f}\n")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2 — LAYER 1: PUT-CALL PARITY
# ─────────────────────────────────────────────────────────────────────────────

print("━" * 70)
print("LAYER 1 — Put-Call Parity")
print("━" * 70)

pcp_lookup = (
    all_known[["date", "strike", "maturity_label", "option_type", "iv_observed"]]
    .dropna(subset=["iv_observed"])
    .assign(option_type=lambda d: d["option_type"].map({"call": "put", "put": "call"}))
    .rename(columns={"iv_observed": "iv_pcp"})
)

test_unknown = test_unknown.merge(
    pcp_lookup[["date", "strike", "maturity_label", "option_type", "iv_pcp"]],
    on=["date", "strike", "maturity_label", "option_type"], how="left"
)

test_unknown["iv_predicted"] = np.nan
mask_pcp = test_unknown["iv_pcp"].notna()
test_unknown.loc[mask_pcp, "iv_predicted"] = test_unknown.loc[mask_pcp, "iv_pcp"]
test_unknown.drop(columns=["iv_pcp"], inplace=True)

print(f"  Filled by PCP    : {mask_pcp.sum():,}")
print(f"  Still missing    : {test_unknown['iv_predicted'].isna().sum():,}\n")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3 — LAYER 2: SAME-DATE ANCHOR SPREAD
# ─────────────────────────────────────────────────────────────────────────────

print("━" * 70)
print("LAYER 2 — Same-Date Anchor Spread (Test Anchors)")
print("━" * 70)


def anchor_fill(missing_df: pd.DataFrame, known_df: pd.DataFrame, k_neighbors: int = 3) -> pd.Series:
    """
    Fill missing IVs using distance-weighted average of known anchors.
    
    For each missing row, finds k nearest known IVs on the same
    (date, maturity_label) and computes inverse-distance weighted average.
    
    Parameters
    ----------
    missing_df : pd.DataFrame
        DataFrame with missing IVs (iv_predicted column)
    known_df : pd.DataFrame
        DataFrame with known IVs (iv_observed column)
    k_neighbors : int
        Number of nearest neighbors to use
    
    Returns
    -------
    pd.Series
        Filled IV predictions
    """
    filled = missing_df["iv_predicted"].copy()
    
    for idx, row in missing_df[filled.isna()].iterrows():
        slice_df = known_df[
            (known_df["date"] == row["date"]) &
            (known_df["maturity_label"] == row["maturity_label"])
        ].dropna(subset=["iv_observed"])
        
        if len(slice_df) == 0:
            continue
        
        dists = np.abs(slice_df["moneyness"].values - row["moneyness"])
        idx_near = np.argsort(dists)[:k_neighbors]
        d = dists[idx_near] + 1e-6
        weights = 1.0 / d
        weights /= weights.sum()
        filled.at[idx] = float(np.dot(weights, slice_df["iv_observed"].iloc[idx_near].values))
    
    return filled


test_unknown["iv_predicted"] = anchor_fill(test_unknown, all_known, k_neighbors=config.anchor_neighbors)

print(f"  Filled by anchors : {test_unknown['iv_predicted'].notna().sum():,}")
print(f"  Still missing     : {test_unknown['iv_predicted'].isna().sum():,}\n")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4 — SVI PARAMETRIC MODEL
# ─────────────────────────────────────────────────────────────────────────────


def svi_w(k: np.ndarray, a: float, b: float, rho: float, m: float, sigma: float) -> np.ndarray:
    """SVI total-variance smile: w(k)"""
    return a + b * (rho * (k - m) + np.sqrt((k - m) ** 2 + sigma ** 2))


def fit_svi(k_arr: np.ndarray, w_arr: np.ndarray) -> Optional[np.ndarray]:
    """
    Fit SVI parameters to observed (k, w) pairs.
    
    Returns params array or None if fit failed.
    For sparse data (<5 points), returns linear interpolator.
    """
    k_arr = np.asarray(k_arr, float)
    w_arr = np.asarray(w_arr, float)
    mask = np.isfinite(k_arr) & np.isfinite(w_arr) & (w_arr > 0)
    k_arr, w_arr = k_arr[mask], w_arr[mask]
    
    if len(k_arr) < 3:
        return None
    
    if len(k_arr) < 5:
        order = np.argsort(k_arr)
        return ("linear", k_arr[order], w_arr[order])
    
    w_mean = w_arr.mean()
    
    def objective(p):
        a, b, rho, m, sigma = p
        w_fit = svi_w(k_arr, a, b, rho, m, sigma)
        resid = w_fit - w_arr
        reg = 1e-3 * (a ** 2 + b ** 2 + rho ** 2 + m ** 2 + sigma ** 2)
        return np.sum(resid ** 2) / len(resid) + reg
    
    bounds = config.svi_bounds
    best_params, best_val = None, np.inf
    
    for rho0 in [-0.4, -0.1, 0.1]:
        for b0 in [0.05, 0.15, 0.25]:
            x0 = [w_mean * 0.5, b0, rho0, 0.0, 0.15]
            try:
                res = minimize(objective, x0, bounds=bounds, method="L-BFGS-B",
                               options={"maxiter": 800, "ftol": 1e-12})
                if res.fun < best_val:
                    best_val, best_params = res.fun, res.x
            except Exception:
                pass
    
    return best_params if best_params is not None else None


def svi_predict(params, k_query: np.ndarray) -> Optional[np.ndarray]:
    """Apply fitted SVI params to query k values."""
    if params is None:
        return None
    if isinstance(params, tuple) and params[0] == "linear":
        _, k_pts, w_pts = params
        return np.interp(k_query, k_pts, w_pts, left=w_pts[0], right=w_pts[-1])
    return svi_w(k_query, *params)


# ─────────────────────────────────────────────────────────────────────────────
# Build SVI prior — precomputed PER DATE
# ─────────────────────────────────────────────────────────────────────────────

print("━" * 70)
print("COMPUTING DATE-LEVEL FEATURES (vectorised, no leakage)")
print("━" * 70)

all_dates_sorted = sorted(all_known["date"].unique())
train_dates = sorted(train["date"].unique())

# Precompute ATM IV per date (expanding window)
atm_by_date = {}
for date in all_dates_sorted:
    past = all_known[all_known["date"] < date]
    entry = {}
    for mat in MATURITIES:
        atm_slice = past[
            (past["maturity_label"] == mat) &
            (past["moneyness"].between(0.97, 1.03))
        ]["iv_observed"]
        entry[mat] = float(atm_slice.mean()) if len(atm_slice) > 0 else global_median_iv
    atm_by_date[date] = entry

# Precompute skew per date
skew_by_date = {}
for date in all_dates_sorted:
    past = all_known[all_known["date"] < date]
    put_side = past[past["moneyness"] < 0.95]["iv_observed"].mean()
    call_side = past[past["moneyness"] > 1.05]["iv_observed"].mean()
    skew_by_date[date] = float(put_side - call_side) if (np.isfinite(put_side) and np.isfinite(call_side)) else 0.0

# Fit SVI on each (date, maturity) slice
svi_cache = {}
for (date, mat), grp in all_known.groupby(["date", "maturity_label"]):
    obs = grp.dropna(subset=["w_obs"])
    if len(obs) < 2:
        svi_cache[(date, mat)] = None
        continue
    k = np.log(obs["moneyness"].values)
    w = obs["w_obs"].values
    svi_cache[(date, mat)] = fit_svi(k, w)

print(f"  SVI fits computed  : {len(svi_cache):,} (date × maturity slices)")


def get_w_prior(date, mat, moneyness_arr, tau_arr):
    """Get SVI prior total variance for given inputs"""
    params = svi_cache.get((date, mat))
    k = np.log(np.asarray(moneyness_arr))
    w_hat = svi_predict(params, k)
    if w_hat is None:
        atm_iv = atm_by_date.get(date, {}).get(mat, global_median_iv)
        tau = TAU_MAP[mat]
        w_hat = np.full_like(k, iv_to_w(atm_iv, tau))
    lo, hi = w_bounds.get(mat, (1e-5, 2.0))
    return np.clip(np.asarray(w_hat), lo, hi)


all_known["w_prior"] = np.nan
for (date, mat), grp in all_known.groupby(["date", "maturity_label"]):
    w_prior = get_w_prior(date, mat, grp["moneyness"].values, grp["tau"].values)
    all_known.loc[grp.index, "w_prior"] = w_prior

all_known["iv_prior"] = w_to_iv(all_known["w_prior"], all_known["tau"])
print(f"  SVI prior computed for all_known rows\n")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 5 — REGIME DETECTION
# ─────────────────────────────────────────────────────────────────────────────

print("━" * 70)
print("REGIME DETECTION — KMeans on train dates only")
print("━" * 70)


def build_regime_features(dates: List) -> pd.DataFrame:
    """Build regime features using SAME-DAY observed IVs (no leakage)."""
    rows = []
    for date in dates:
        day = all_known[all_known["date"] == date]
        atm = day["moneyness"].between(0.97, 1.03)

        s1 = day[(day["maturity_label"] == "1M") & atm]["iv_observed"]
        s3 = day[(day["maturity_label"] == "3M") & atm]["iv_observed"]
        s6 = day[(day["maturity_label"] == "6M") & atm]["iv_observed"]

        atm_1m = float(s1.mean()) if len(s1) > 0 else global_median_iv
        atm_3m = float(s3.mean()) if len(s3) > 0 else global_median_iv
        atm_6m = float(s6.mean()) if len(s6) > 0 else global_median_iv
        slope = atm_6m - atm_1m

        put_iv = day[day["moneyness"] < 0.95]["iv_observed"].mean()
        call_iv = day[day["moneyness"] > 1.05]["iv_observed"].mean()
        skew = float(put_iv - call_iv) if (np.isfinite(put_iv) and np.isfinite(call_iv)) else 0.0

        iv_std = float(day["iv_observed"].std()) if len(day) > 3 else 0.0
        far_put = day[day["moneyness"] < 0.90]["iv_observed"].mean()
        wing = float(far_put) if np.isfinite(far_put) else atm_3m

        rows.append({
            "date": date, "atm": atm_3m, "slope": slope, "skew": skew,
            "atm_1m": atm_1m, "atm_6m": atm_6m,
            "iv_std": iv_std, "wing": wing
        })
    return pd.DataFrame(rows).set_index("date")


regime_feats_train = build_regime_features(train_dates)
regime_feats_all = build_regime_features(all_dates_sorted)

scaler = StandardScaler()
X_train_regime = scaler.fit_transform(
    regime_feats_train[["atm", "slope", "skew", "iv_std", "wing"]].fillna(0)
)

km = KMeans(n_clusters=3, random_state=config.random_seed, n_init=30)
km.fit(X_train_regime)

# Order regimes by ATM level
order = {
    old: new for new, old in enumerate(
        regime_feats_train.assign(c=km.labels_)
        .groupby("c")["atm"].mean().sort_values().index
    )
}

# Assign regimes (train and test)
X_all_regime = scaler.transform(
    regime_feats_all[["atm", "slope", "skew", "iv_std", "wing"]].fillna(0)
)
all_labels_raw = km.predict(X_all_regime)
regime_map = {d: order[c] for d, c in zip(all_dates_sorted, all_labels_raw)}

labels = ["Calm", "Normal", "Turbulent"]
for i, cnt in pd.Series(regime_map).value_counts().sort_index().items():
    print(f"  Regime {i} ({labels[i]:9s}): {cnt} dates")
print()

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 6 — FEATURE ENGINEERING (ENHANCED)
# ─────────────────────────────────────────────────────────────────────────────


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build the full feature matrix with enhanced features including deep OTM.
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with columns: moneyness, tau, maturity_label, option_type, date, w_prior
    
    Returns
    -------
    pd.DataFrame
        Feature matrix (no NaNs)
    """
    f = pd.DataFrame(index=df.index)
    
    k = np.log(df["moneyness"].values.astype(float))
    tau = df["tau"].values.astype(float)
    m = df["moneyness"].values.astype(float)
    
    # Moneyness geometry
    f["k"] = k
    f["k_sq"] = k ** 2
    f["k_cu"] = k ** 3
    f["abs_k"] = np.abs(k)
    f["moneyness"] = m
    f["m_minus_1"] = m - 1.0
    f["otm_put"] = ((m < 0.97) * (1 - m)).clip(0)
    f["otm_call"] = ((m > 1.03) * (m - 1)).clip(0)
    
    # ENHANCED: Deep OTM features for extreme moneyness
    f["deep_otm_put"] = ((m < 0.85) * (0.85 - m)).clip(0) ** 2
    f["deep_otm_call"] = ((m > 1.15) * (m - 1.15)).clip(0) ** 2
    f["extreme_put"] = (m < 0.80).astype(float)
    f["extreme_call"] = (m > 1.20).astype(float)
    
    # Asymmetric skew features
    is_otm_put = (m < 0.97).astype(float)
    is_otm_call = (m > 1.03).astype(float)
    put_dist = np.maximum(0.97 - m, 0.0)
    call_dist = np.maximum(m - 1.03, 0.0)
    
    f["put_skew"] = is_otm_put * put_dist
    f["call_skew"] = is_otm_call * call_dist
    f["put_skew_sq"] = is_otm_put * put_dist ** 2
    f["call_skew_sq"] = is_otm_call * call_dist ** 2
    f["signed_k"] = k * np.where(m < 1.0, -1.0, 1.0)
    
    # Time geometry
    f["tau"] = tau
    f["log_tau"] = np.log(np.maximum(tau, 1e-9))
    f["sqrt_tau"] = np.sqrt(tau)
    f["mat_num"] = df["maturity_label"].map(MAT_ORDER).values
    
    # Cross terms (k × tau features)
    for g in [0.25, 0.33, 0.50]:
        tg = np.maximum(tau, 1e-9) ** g
        tag = int(g * 100)
        f[f"k_tg{tag}"] = k / tg
        f[f"k2_tg{tag}"] = k ** 2 / tg
    f["k_x_tau"] = k * tau
    f["k_x_logtau"] = k * np.log(np.maximum(tau, 1e-9))
    f["abs_k_x_sqtau"] = np.abs(k) * np.sqrt(tau)
    
    # Option type
    f["is_call"] = (df["option_type"] == "call").astype(int).values
    
    # Calendar features
    dow = df["date"].dt.dayofweek.values
    woy = df["date"].dt.isocalendar().week.astype(int).values
    f["dow_sin"] = np.sin(2 * np.pi * dow / 5)
    f["dow_cos"] = np.cos(2 * np.pi * dow / 5)
    f["woy_sin"] = np.sin(2 * np.pi * woy / 52)
    f["woy_cos"] = np.cos(2 * np.pi * woy / 52)
    
    # Date-level features
    f["regime"] = df["date"].map(regime_map).fillna(1).astype(float).values
    f["atm_3m"] = df["date"].map(lambda d: atm_by_date.get(d, {}).get("3M", global_median_iv)).values
    f["atm_1m"] = df["date"].map(lambda d: atm_by_date.get(d, {}).get("1M", global_median_iv)).values
    f["atm_6m"] = df["date"].map(lambda d: atm_by_date.get(d, {}).get("6M", global_median_iv)).values
    f["term_slope"] = f["atm_6m"] - f["atm_1m"]
    f["skew"] = df["date"].map(skew_by_date).fillna(0.0).values
    
    # Regime interactions
    f["atm_x_regime"] = f["atm_3m"] * f["regime"]
    f["slope_x_regime"] = f["term_slope"] * f["regime"]
    f["skew_x_k"] = f["skew"] * k
    f["put_skew_x_regime"] = f["put_skew"] * f["regime"]
    f["call_skew_x_regime"] = f["call_skew"] * f["regime"]
    f["put_skew_x_atm"] = f["put_skew"] * f["atm_3m"]
    f["wing_x_regime"] = f["skew"] * f["regime"] * np.abs(k)
    
    # ENHANCED: Deep OTM interactions
    f["deep_put_x_regime"] = f["deep_otm_put"] * f["regime"]
    f["deep_call_x_regime"] = f["deep_otm_call"] * f["regime"]
    
    # SVI prior
    f["w_prior"] = df["w_prior"].fillna(global_median_w).values
    f["iv_prior"] = w_to_iv(f["w_prior"], tau)
    f["log_w_prior"] = np.log(np.maximum(f["w_prior"], 1e-9))
    
    # Smile shape features
    atm_w = iv_to_w(f["atm_3m"].values, tau)
    f["w_prior_minus_atm"] = f["w_prior"] - atm_w
    
    return f.astype(float)


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 7 — LAYER 3: XGBoost + LightGBM RESIDUAL MODEL
# ─────────────────────────────────────────────────────────────────────────────

print("━" * 70)
print("LAYER 3 — XGBoost + LightGBM Residual Model")
print("━" * 70)

train_ml = all_known.dropna(subset=["iv_observed", "w_prior"]).copy()
X_tr = make_features(train_ml)
y_iv = train_ml["iv_observed"].values
y_prior = train_ml["iv_prior"].values
y_resid = y_iv - y_prior

print(f"  Training samples  : {len(X_tr):,}")
print(f"  Feature count     : {X_tr.shape[1]}")
print(f"  Residual mean     : {y_resid.mean():.4f}  std: {y_resid.std():.4f}")
print(f"  (vs raw IV mean   : {y_iv.mean():.2f}  std: {y_iv.std():.2f})")

# Time-series cross-validation
print("\n  Cross-validating XGBoost hyperparameters...")

tscv = TimeSeriesSplit(n_splits=config.n_folds_cv)
best_xgb_params = None
best_cv_score = np.inf

for max_depth in [4, 6]:
    for lr in [0.02, 0.05]:
        for reg_lambda in [0.5, 2.0]:
            fold_rmse = []
            for tr_idx, val_idx in tscv.split(X_tr):
                Xc_tr, yc_tr = X_tr.iloc[tr_idx], y_resid[tr_idx]
                Xc_v, yc_v = X_tr.iloc[val_idx], y_resid[val_idx]
                y_prior_v = y_prior[val_idx]
                
                m = xgb.XGBRegressor(
                    n_estimators=400, max_depth=max_depth,
                    learning_rate=lr, subsample=0.8,
                    colsample_bytree=0.7, reg_lambda=reg_lambda,
                    min_child_weight=3, random_state=config.random_seed,
                    early_stopping_rounds=20, n_jobs=-1, verbosity=0
                )
                m.fit(Xc_tr, yc_tr, eval_set=[(Xc_v, yc_v)], verbose=False)
                resid_pred = m.predict(Xc_v)
                iv_pred = y_prior_v + resid_pred
                iv_true = y_iv[val_idx]
                rmse = np.sqrt(np.mean((iv_pred - iv_true) ** 2))
                fold_rmse.append(rmse)
            
            score = np.mean(fold_rmse)
            if score < best_cv_score:
                best_cv_score = score
                best_xgb_params = dict(max_depth=max_depth, learning_rate=lr, reg_lambda=reg_lambda)

print(f"  Best XGB params   : {best_xgb_params}")
print(f"  Best CV RMSE      : {best_cv_score:.4f}%")

# Train final models
xgb_model = xgb.XGBRegressor(
    n_estimators=600, **best_xgb_params,
    subsample=0.8, colsample_bytree=0.7,
    min_child_weight=3, random_state=config.random_seed,
    n_jobs=-1, verbosity=0
)
xgb_model.fit(X_tr, y_resid)

lgb_model = lgb.LGBMRegressor(
    n_estimators=600, **best_xgb_params,
    subsample=0.8, colsample_bytree=0.7,
    min_child_samples=5, random_state=0,
    n_jobs=-1, verbose=-1
)
lgb_model.fit(X_tr, y_resid)

print("  Models trained (XGBoost + LightGBM).\n")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 8 — OPTIMISE ENSEMBLE WEIGHTS
# ─────────────────────────────────────────────────────────────────────────────

print("  Optimising ensemble weights...")

xgb_cv, lgb_cv, true_iv_cv, prior_iv_cv = [], [], [], []
for tr_idx, val_idx in tscv.split(X_tr):
    Xc_tr, yc_tr = X_tr.iloc[tr_idx], y_resid[tr_idx]
    Xc_v = X_tr.iloc[val_idx]
    prior_fold = y_prior[val_idx]
    true_fold = y_iv[val_idx]
    
    m_xgb = xgb.XGBRegressor(n_estimators=400, **best_xgb_params,
                              subsample=0.8, colsample_bytree=0.7,
                              min_child_weight=3, random_state=config.random_seed,
                              early_stopping_rounds=20, n_jobs=-1, verbosity=0)
    m_xgb.fit(Xc_tr, yc_tr, eval_set=[(Xc_v, y_resid[val_idx])], verbose=False)
    xgb_cv.extend(m_xgb.predict(Xc_v).tolist())
    
    m_lgb = lgb.LGBMRegressor(n_estimators=400, **best_xgb_params,
                               subsample=0.8, colsample_bytree=0.7,
                               min_child_samples=5, random_state=0,
                               n_jobs=-1, verbose=-1)
    m_lgb.fit(Xc_tr, yc_tr)
    lgb_cv.extend(m_lgb.predict(Xc_v).tolist())
    
    true_iv_cv.extend(true_fold.tolist())
    prior_iv_cv.extend(prior_fold.tolist())

xgb_cv = np.array(xgb_cv)
lgb_cv = np.array(lgb_cv)
true_iv_cv = np.array(true_iv_cv)
prior_iv_cv = np.array(prior_iv_cv)

best_alpha, best_ens_rmse = 0.8, np.inf
for alpha in np.arange(0.3, 1.01, 0.05):
    iv_pred_ens = prior_iv_cv + alpha * xgb_cv + (1 - alpha) * lgb_cv
    rmse = np.sqrt(np.mean((iv_pred_ens - true_iv_cv) ** 2))
    if rmse < best_ens_rmse:
        best_ens_rmse = rmse
        best_alpha = alpha

print(f"  Best XGB weight α : {best_alpha:.2f} (LightGBM: {1 - best_alpha:.2f})")
print(f"  Ensemble CV RMSE  : {best_ens_rmse:.4f}%\n")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 9 — PREDICT TEST UNKNOWNS
# ─────────────────────────────────────────────────────────────────────────────

print("━" * 70)
print("PREDICTING TEST UNKNOWNS")
print("━" * 70)

# Compute SVI prior for test_unknown
test_unknown["w_prior"] = np.nan
for (date, mat), grp in test_unknown.groupby(["date", "maturity_label"]):
    w_p = get_w_prior(date, mat, grp["moneyness"].values, grp["tau"].values)
    test_unknown.loc[grp.index, "w_prior"] = w_p
test_unknown["iv_prior"] = w_to_iv(test_unknown["w_prior"], test_unknown["tau"])

# Build features
X_test = make_features(test_unknown)

# Residual predictions
xgb_resid = xgb_model.predict(X_test)
lgb_resid = lgb_model.predict(X_test)
blend_resid = best_alpha * xgb_resid + (1 - best_alpha) * lgb_resid

test_unknown["iv_from_model"] = test_unknown["iv_prior"].values + blend_resid

# Identify PCP rows
pcp_row_id_set = set()
for _, row in test_unknown.iterrows():
    match = all_known[
        (all_known["date"] == row["date"]) &
        (all_known["strike"] == row["strike"]) &
        (all_known["maturity_label"] == row["maturity_label"]) &
        (all_known["option_type"] != row["option_type"]) &
        (all_known["iv_observed"].notna())
    ]
    if len(match) > 0:
        pcp_row_id_set.add(row["row_id"])

# Apply blending
for _, row in test_unknown.iterrows():
    rid = row["row_id"]
    model_iv = row["iv_from_model"]
    
    if rid in pcp_row_id_set:
        pass
    else:
        slice_known = all_known[
            (all_known["date"] == row["date"]) &
            (all_known["maturity_label"] == row["maturity_label"])
        ].dropna(subset=["iv_observed"])
        
        if len(slice_known) == 0:
            test_unknown.loc[test_unknown["row_id"] == rid, "iv_predicted"] = model_iv
        else:
            min_dist = np.abs(slice_known["moneyness"].values - row["moneyness"]).min()
            anchor_weight = float(np.clip(1.0 - (min_dist / 0.10) * 0.8, 0.2, 1.0))
            anchor_iv = row["iv_predicted"]
            blended = anchor_weight * anchor_iv + (1 - anchor_weight) * model_iv
            test_unknown.loc[test_unknown["row_id"] == rid, "iv_predicted"] = blended

test_unknown.drop(columns=["iv_from_model"], inplace=True)

print(f"  Total filled: {test_unknown['iv_predicted'].notna().sum():,} / {len(test_unknown):,}")
print(f"  IV range    : [{test_unknown['iv_predicted'].min():.2f}, {test_unknown['iv_predicted'].max():.2f}]%")
print(f"  IV mean     : {test_unknown['iv_predicted'].mean():.2f}%")
print(f"  IV prior mean: {test_unknown['iv_prior'].mean():.2f}%\n")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 10 — LAYER 4: ARBITRAGE-FREE CLEANUP
# ─────────────────────────────────────────────────────────────────────────────

print("━" * 70)
print("LAYER 4 — Arbitrage-Free Cleanup (in w-space)")
print("━" * 70)

# Build full test dataframe
pred_lookup = test_unknown.set_index("row_id")["iv_predicted"].to_dict()
test_full = test.copy()
test_full["tau"] = test_full["maturity_days"] / 252

test_full["iv_final"] = test_full["iv_observed"].copy()
test_full.loc[test_full["iv_observed"].isna(), "iv_final"] = \
    test_full.loc[test_full["iv_observed"].isna(), "row_id"].map(pred_lookup)

test_full["w_final"] = iv_to_w(test_full["iv_final"].fillna(global_median_iv), test_full["tau"])

calendar_fixes = 0
butterfly_fixes = 0
predicted_row_ids = set(test_unknown["row_id"])

# Calendar spread enforcement
for (date, strike), grp in test_full.groupby(["date", "strike"]):
    if len(grp) < 2:
        continue
    grp_s = grp.sort_values("maturity_days")
    w_vals = grp_s["w_final"].values.copy()
    obs = grp_s["iv_observed"].notna().values
    
    w_fixed = w_vals.copy()
    running_max = w_vals[0]
    for i in range(1, len(w_fixed)):
        running_max = max(running_max, w_fixed[i - 1])
        if w_fixed[i] < running_max and not obs[i]:
            w_fixed[i] = running_max
    
    changed = np.sum(np.abs(w_fixed - w_vals) > 1e-9)
    if changed > 0:
        calendar_fixes += changed
        test_full.loc[grp_s.index, "w_final"] = w_fixed

# Butterfly convexity enforcement
for (date, mat), grp in test_full.groupby(["date", "maturity_label"]):
    if len(grp) < 4:
        continue
    grp_s = grp.sort_values("moneyness")
    k_vals = np.log(grp_s["moneyness"].values)
    w_vals = grp_s["w_final"].values.copy()
    obs = grp_s["iv_observed"].notna().values
    
    dk = np.diff(k_vals)
    dw = np.diff(w_vals)
    slopes = dw / np.maximum(dk, 1e-8)
    d2w = np.diff(slopes)
    
    if not np.any(d2w < config.butterfly_threshold):
        continue
    
    obs_k = k_vals[obs]
    obs_w = w_vals[obs]
    
    if len(obs_k) >= 2:
        try:
            anchor_interp = PchipInterpolator(obs_k, obs_w, extrapolate=True)
            w_smooth = w_vals.copy()
            for i, is_obs in enumerate(obs):
                if not is_obs:
                    w_smooth[i] = float(anchor_interp(k_vals[i]))
        except Exception:
            w_smooth = w_vals.copy()
    else:
        try:
            w_smooth = PchipInterpolator(k_vals, w_vals, extrapolate=True)(k_vals)
        except Exception:
            w_smooth = w_vals.copy()
    
    lo, hi = w_bounds.get(mat, (1e-5, 2.0))
    slice_max = float(np.nanmax(w_vals))
    w_smooth = np.clip(w_smooth, lo, min(hi, slice_max * 1.5))
    
    n_fixed = int(np.sum(np.abs(w_smooth - w_vals) > 1e-6))
    if n_fixed > 0:
        butterfly_fixes += n_fixed
        test_full.loc[grp_s.index, "w_final"] = w_smooth

# Convert back to IV
test_full["iv_final"] = w_to_iv(test_full["w_final"], test_full["tau"])

# PCP Re-averaging pass
pcp_restore = 0
for (date, strike, mat), grp in test_full.groupby(["date", "strike", "maturity_label"]):
    if len(grp) != 2:
        continue
    call_row = grp[grp["option_type"] == "call"]
    put_row = grp[grp["option_type"] == "put"]
    if len(call_row) == 0 or len(put_row) == 0:
        continue
    
    call_obs = call_row["iv_observed"].notna().values[0]
    put_obs = put_row["iv_observed"].notna().values[0]
    call_iv = float(call_row["iv_final"].values[0])
    put_iv = float(put_row["iv_final"].values[0])
    
    if abs(call_iv - put_iv) < 0.01:
        continue
    
    if call_obs and not put_obs:
        test_full.loc[put_row.index, "iv_final"] = call_iv
        pcp_restore += 1
    elif put_obs and not call_obs:
        test_full.loc[call_row.index, "iv_final"] = put_iv
        pcp_restore += 1
    elif not call_obs and not put_obs:
        avg_iv = (call_iv + put_iv) / 2.0
        test_full.loc[call_row.index, "iv_final"] = avg_iv
        test_full.loc[put_row.index, "iv_final"] = avg_iv
        pcp_restore += 1

# ENHANCED: Final aggressive PCP enforcement pass
final_pcp_fixes = 0
for (date, strike, mat), grp in test_full.groupby(["date", "strike", "maturity_label"]):
    if len(grp) != 2:
        continue
    call_row = grp[grp["option_type"] == "call"]
    put_row = grp[grp["option_type"] == "put"]
    if len(call_row) == 0 or len(put_row) == 0:
        continue
    
    call_obs = call_row["iv_observed"].notna().values[0]
    put_obs = put_row["iv_observed"].notna().values[0]
    
    if call_obs and not put_obs:
        test_full.loc[put_row.index, "iv_final"] = call_row["iv_final"].values[0]
        final_pcp_fixes += 1
    elif put_obs and not call_obs:
        test_full.loc[call_row.index, "iv_final"] = put_row["iv_final"].values[0]
        final_pcp_fixes += 1
    elif not call_obs and not put_obs:
        avg_iv = (call_row["iv_final"].values[0] + put_row["iv_final"].values[0]) / 2
        test_full.loc[call_row.index, "iv_final"] = avg_iv
        test_full.loc[put_row.index, "iv_final"] = avg_iv
        final_pcp_fixes += 1

iv_before_arb = test_full.loc[test_full["row_id"].isin(predicted_row_ids), "iv_final"].mean()

print(f"  Calendar fixes      : {calendar_fixes:,}")
print(f"  Butterfly fixes     : {butterfly_fixes:,}")
print(f"  PCP re-averaged     : {pcp_restore:,}")
print(f"  Final PCP fixes     : {final_pcp_fixes:,}")
print(f"  IV mean (post-arb)  : {iv_before_arb:.2f}%\n")

# Write back to test_unknown
for idx, row in test_full[test_full["row_id"].isin(test_unknown["row_id"])].iterrows():
    test_unknown.loc[test_unknown["row_id"] == row["row_id"], "iv_predicted"] = row["iv_final"]

# Final safety clip
before = test_unknown["iv_predicted"].copy()
test_unknown["iv_predicted"] = test_unknown["iv_predicted"].clip(5.0, 150.0)
print(f"  Clipped < 5     : {(before < 5.0).sum():,}")
print(f"  Clipped > 150   : {(before > 150.0).sum():,}\n")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 11 — OUTPUT
# ─────────────────────────────────────────────────────────────────────────────

print("━" * 70)
print("WRITING submission.csv")
print("━" * 70)

req_ids = set(sample["row_id"])
pred_ids = set(test_unknown["row_id"])
miss_ids = req_ids - pred_ids

if miss_ids:
    print(f"  WARNING: {len(miss_ids)} missing row_ids — filling with global median")
    extra = pd.DataFrame({"row_id": list(miss_ids), "iv_predicted": global_median_iv})
    submission = pd.concat([test_unknown[["row_id", "iv_predicted"]], extra], ignore_index=True)
else:
    submission = test_unknown[["row_id", "iv_predicted"]].copy()

submission = submission.merge(sample[["row_id"]], on="row_id", how="right").sort_values("row_id")
submission["iv_predicted"] = submission["iv_predicted"].clip(lower=5.0).fillna(global_median_iv).round(2)
submission.to_csv("submission.csv", index=False)

print(f"  Rows written : {len(submission):,}")
print(f"  IV min       : {submission['iv_predicted'].min():.2f}%")
print(f"  IV max       : {submission['iv_predicted'].max():.2f}%")
print(f"  IV mean      : {submission['iv_predicted'].mean():.2f}%")
print(f"  IV std       : {submission['iv_predicted'].std():.2f}%")
print("\n  ✓ submission.csv written")
print("=" * 70)

# ─────────────────────────────────────────────────────────────────────────────
# DIAGNOSTICS
# ─────────────────────────────────────────────────────────────────────────────

print("\nDIAGNOSTICS — In-sample (train) performance")
print("─" * 70)
y_tr_pred_resid = xgb_model.predict(X_tr)
y_tr_pred_iv = y_prior + y_tr_pred_resid
rmse = np.sqrt(np.mean((y_tr_pred_iv - y_iv) ** 2))
mae = np.mean(np.abs(y_tr_pred_iv - y_iv))
print(f"  Train RMSE : {rmse:.4f}%")
print(f"  Train MAE  : {mae:.4f}%")
print(f"  Best CV RMSE: {best_cv_score:.4f}%  ← out-of-sample estimate")

print("\nDIAGNOSTICS — Prediction distribution by maturity")
print("─" * 70)
for mat in MATURITIES:
    sub = test_unknown[test_unknown["maturity_label"] == mat]["iv_predicted"]
    if len(sub):
        print(f"  {mat}: n={len(sub):4d}  mean={sub.mean():.2f}  "
              f"std={sub.std():.2f}  min={sub.min():.2f}  max={sub.max():.2f}")

print("\nDIAGNOSTICS — Top 15 Feature Importances")
print("─" * 70)
feats = X_tr.columns.tolist()
imps = xgb_model.feature_importances_
for fname, fi in sorted(zip(feats, imps), key=lambda x: -x[1])[:15]:
    bar = "█" * int(fi * 300)
    print(f"  {fname:<28s}  {fi:.4f}  {bar}")

print("\n Downloaded Submit submission.csv")
print("=" * 70)