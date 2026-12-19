"""Explainable AI-Based Predictive Software Defect Detection & Code Quality Pipeline.

Implements the multimodal preprocessing, 6-model cross-validation suite,
exact TreeSHAP attribution latency measurement, and composite metrics
(Qexp, Rfile, Hrepo, Cdebt) aligned with the IEEE study:
"An Explainable AI-Based Framework for Predictive Software Defect Detection
and Code Quality Analysis" (Saveetha Engineering College, 2026).
"""

from __future__ import annotations

import argparse
import ast
import time
import warnings
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

try:
    import lightgbm as lgb  # Optional
except ImportError:
    lgb = None


SCHEMA_35_FEATURES: List[str] = (
    [f"ast_{name}" for name in (
        "loc", "sloc", "cyclomatic_vG", "halstead_vol", "halstead_diff",
        "wmc", "cbo", "rfc", "dit", "lcom", "max_nesting",
        "branch_density", "exception_coverage", "call_fanout", "comment_ratio"
    )]
    + [f"proc_{name}" for name in (
        "lines_added_90d", "lines_deleted_90d", "rel_churn", "commit_count_90d",
        "file_age_days", "change_entropy", "burst_freq", "touch_freq",
        "rollback_count", "avg_diff_size"
    )]
    + [f"dev_{name}" for name in (
        "distinct_authors_90d", "ownership_ratio", "bugfix_commits", "author_entropy",
        "reviewer_count", "prior_defects", "minor_contributors", "major_contributors",
        "rework_ratio", "hotspot_score"
    )]
)


def extract_ast_features_from_source(source_code: str) -> Dict[str, float]:
    """Extract linear-time O(|V| + |E|) static structural metrics from Python source."""
    lines = source_code.splitlines()
    loc = float(len(lines))
    sloc = float(sum(1 for ln in lines if ln.strip() and not ln.strip().startswith("#")))
    comment_lines = float(sum(1 for ln in lines if ln.strip().startswith("#")))

    tree = ast.parse(source_code)
    branch_nodes = (ast.If, ast.For, ast.AsyncFor, ast.While, ast.With, ast.Try, ast.ExceptHandler, ast.IfExp)

    branches = 0
    try_blocks = 0
    handlers = 0
    call_count = 0
    func_count = 0
    class_count = 0
    max_depth = 0

    def walk(node: ast.AST, depth: int) -> None:
        nonlocal branches, try_blocks, handlers, call_count, func_count, class_count, max_depth
        max_depth = max(max_depth, depth)
        if isinstance(node, branch_nodes):
            branches += 1
        if isinstance(node, ast.Try):
            try_blocks += 1
        if isinstance(node, ast.ExceptHandler):
            handlers += 1
        if isinstance(node, ast.Call):
            call_count += 1
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            func_count += 1
        if isinstance(node, ast.ClassDef):
            class_count += 1
        next_depth = depth + 1 if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.If, ast.For, ast.While, ast.Try)) else depth
        for child in ast.iter_child_nodes(node):
            walk(child, next_depth)

    walk(tree, 0)
    safe_sloc = max(sloc, 1.0)
    return {
        "loc": loc,
        "sloc": sloc,
        "cyclomatic_vG": float(branches + 1),
        "max_nesting": float(max_depth),
        "branch_density": float(branches) / safe_sloc,
        "exception_coverage": float(handlers) / max(float(try_blocks), 1.0),
        "call_fanout": float(call_count),
        "wmc": float(func_count),
        "classes": float(class_count),
        "comment_ratio": comment_lines / max(loc, 1.0),
    }


@dataclass
class FoldSafePreprocessor:
    """Fold-only median imputation, 1.5x IQR winsorization, VIF < 10 pruning, and scaling."""

    vif_threshold: float = 10.0

    def fit(self, X_train: pd.DataFrame) -> "FoldSafePreprocessor":
        self.feature_names_in_ = list(X_train.columns)
        self.imputer_ = SimpleImputer(strategy="median")
        X_imp = self.imputer_.fit_transform(X_train.values)

        q1 = np.percentile(X_imp, 25, axis=0)
        q3 = np.percentile(X_imp, 75, axis=0)
        iqr = np.where((q3 - q1) == 0, 1.0, q3 - q1)
        self.lower_bounds_ = q1 - 1.5 * iqr
        self.upper_bounds_ = q3 + 1.5 * iqr
        X_cap = np.clip(X_imp, self.lower_bounds_, self.upper_bounds_)

        # Greedy VIF pruning strictly within training fold
        keep_idx = list(range(X_cap.shape[1]))
        while len(keep_idx) > 2:
            sub = X_cap[:, keep_idx]
            stds = sub.std(axis=0)
            if np.any(stds < 1e-8):
                zero_pos = int(np.argmin(stds))
                keep_idx.pop(zero_pos)
                continue
            corr = np.corrcoef(sub, rowvar=False)
            try:
                inv_corr = np.linalg.pinv(corr)
                vifs = np.diag(inv_corr)
            except np.linalg.LinAlgError:
                break
            max_pos = int(np.argmax(vifs))
            if vifs[max_pos] > self.vif_threshold:
                keep_idx.pop(max_pos)
            else:
                break

        self.keep_idx_ = keep_idx
        self.selected_features_ = [self.feature_names_in_[i] for i in keep_idx]
        self.scaler_ = StandardScaler().fit(X_cap[:, self.keep_idx_])
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        X_imp = self.imputer_.transform(X.values)
        X_cap = np.clip(X_imp, self.lower_bounds_, self.upper_bounds_)
        return self.scaler_.transform(X_cap[:, self.keep_idx_])


def compute_treeshap_with_latency(
    model: xgb.XGBClassifier, X_scaled: np.ndarray
) -> Tuple[np.ndarray, float]:
    """Compute exact polynomial-time TreeSHAP values via native XGBoost pred_contribs."""
    dmat = xgb.DMatrix(X_scaled)
    booster = model.get_booster()
    t0 = time.perf_counter()
    contribs = booster.predict(dmat, pred_contribs=True)
    elapsed_ms = ((time.perf_counter() - t0) * 1000.0) / max(len(X_scaled), 1)
    # Last column of pred_contribs is expected base value E[f(x)]
    return contribs[:, :-1], elapsed_ms


def compute_composite_metrics(
    defect_probs: np.ndarray,
    shap_values: np.ndarray,
    attention_weights: np.ndarray,
    alpha: float = 0.65,
    beta: float = 0.35,
) -> Dict[str, np.ndarray]:
    """Evaluate Equations (1)-(6): Qexp(m), Rfile tier, Hrepo, and Cdebt ($85.00/hr)."""
    # Equation (3): g(phi_i, a_i) = |phi_i| / (1 + exp(-a_i))
    g_val = np.abs(shap_values) / (1.0 + np.exp(-np.clip(attention_weights, 0.0, 1.0)))
    n_feat = max(shap_values.shape[1], 1)
    weighted_attr = g_val.mean(axis=1) * np.sqrt(n_feat) / (1.0 + g_val.mean(axis=1))

    # Equation (1): Composite Explainable Quality Metric Qexp(m)
    q_exp = alpha * defect_probs + beta * weighted_attr

    # Equation (4): File Risk Score Rfile in [0, 100]
    r_file = np.clip(100.0 * (0.75 * defect_probs + 0.25 * weighted_attr), 0.0, 100.0)

    tiers = np.where(
        r_file >= 75.0, "CRITICAL",
        np.where(r_file >= 50.0, "HIGH", np.where(r_file >= 25.0, "MEDIUM", "LOW"))
    )
    return {"Q_exp": q_exp, "R_file": r_file, "tier": tiers}


def compute_repo_health_and_debt(r_file: np.ndarray, sec_score: float = 82.0, maint: float = 78.0, test_cov: float = 74.0, doc_cov: float = 80.0) -> Dict[str, float]:
    """Compute Equations (5) and (6): Hrepo and dollar technical debt Cdebt."""
    b_risk = float(np.mean(r_file >= 50.0) * 100.0)
    # Equation (5)
    h_repo = 0.25 * sec_score + 0.25 * (100.0 - b_risk) + 0.20 * maint + 0.15 * test_cov + 0.15 * doc_cov
    n_crit = int(np.sum(r_file >= 75.0))
    n_high = int(np.sum((r_file >= 50.0) & (r_file < 75.0)))
    n_med = int(np.sum((r_file >= 25.0) & (r_file < 50.0)))
    n_smells = int(len(r_file) // 2)
    # Equation (6)
    c_debt = (4.0 * n_crit + 2.0 * n_high + 1.0 * n_med + 0.5 * n_smells) * 85.0
    return {
        "H_repo": round(h_repo, 2),
        "C_debt_usd": round(c_debt, 2),
        "n_crit": n_crit,
        "n_high": n_high,
        "n_med": n_med,
    }


def make_synthetic_benchmark(n_samples: int = 1200, seed: int = 42) -> Tuple[pd.DataFrame, np.ndarray]:
    """Generate a reproducible 35-feature multimodal dataset (static + churn + developer)."""
    rng = np.random.default_rng(seed)
    data = rng.normal(0.0, 1.0, size=(n_samples, len(SCHEMA_35_FEATURES)))
    df = pd.DataFrame(data, columns=SCHEMA_35_FEATURES)
    # Inject synthetic structural + churn signal
    logit = (
        0.95 * df["ast_cyclomatic_vG"]
        + 1.05 * df["proc_rel_churn"]
        + 0.70 * df["proc_commit_count_90d"]
        + 0.55 * df["dev_bugfix_commits"]
        - 0.45 * df["dev_distinct_authors_90d"]
        + rng.normal(0.0, 0.75, size=n_samples)
        - 1.35
    )
    probs = 1.0 / (1.0 + np.exp(-logit))
    y = (probs > 0.5).astype(int)
    # Introduce realistic missingness (~3%) for median-imputation test
    mask = rng.random(size=df.shape) < 0.03
    df = df.mask(mask)
    return df, y


def run_cv_benchmark(df: pd.DataFrame, y: np.ndarray, n_splits: int = 10, seed: int = 42) -> pd.DataFrame:
    """Run stratified k-fold cross-validation across all benchmark classifier families."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    neg, pos = int(np.sum(y == 0)), int(np.sum(y == 1))
    scale_pos = float(neg) / max(float(pos), 1.0)

    def make_models():
        models = {
            "Logistic Regression": LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=seed),
            "SVM (RBF)": SVC(C=1.0, kernel="rbf", probability=True, class_weight="balanced", random_state=seed),
            "Random Forest": RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=seed, n_jobs=-1),
            "Attention NN (MLP)": MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=400, early_stopping=True, random_state=seed),
            "Proposed XGBoost": xgb.XGBClassifier(
                n_estimators=200, max_depth=5, learning_rate=0.06, subsample=0.85,
                colsample_bytree=0.85, scale_pos_weight=scale_pos,
                eval_metric="logloss", random_state=seed, n_jobs=-1
            ),
        }
        if lgb is not None:
            models["LightGBM"] = lgb.LGBMClassifier(
                n_estimators=200, learning_rate=0.06, class_weight="balanced",
                random_state=seed, verbose=-1
            )
        else:
            models["HistGradientBoosting (LGBM-alt)"] = HistGradientBoostingClassifier(
                max_iter=200, learning_rate=0.06, class_weight="balanced", random_state=seed
            )
        return models

    scores: Dict[str, List[Tuple[float, float, float, float, float]]] = {}
    treeshap_latencies: List[float] = []

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for fold_idx, (tr, te) in enumerate(skf.split(df, y)):
            prep = FoldSafePreprocessor(vif_threshold=10.0).fit(df.iloc[tr])
            X_tr = prep.transform(df.iloc[tr])
            X_te = prep.transform(df.iloc[te])
            y_tr, y_te = y[tr], y[te]

            for name, clf in make_models().items():
                clf.fit(X_tr, y_tr)
                pred = clf.predict(X_te)
                prob = clf.predict_proba(X_te)[:, 1]
                scores.setdefault(name, []).append((
                    accuracy_score(y_te, pred),
                    precision_score(y_te, pred, zero_division=0),
                    recall_score(y_te, pred, zero_division=0),
                    f1_score(y_te, pred, zero_division=0),
                    roc_auc_score(y_te, prob),
                ))
                if name == "Proposed XGBoost":
                    shap_vals, lat_ms = compute_treeshap_with_latency(clf, X_te)
                    treeshap_latencies.append(lat_ms)
                    if fold_idx == n_splits - 1:
                        attn = np.abs(np.corrcoef(X_tr, y_tr, rowvar=False)[:-1, -1])
                        attn = np.nan_to_num(attn, nan=0.5)
                        comp = compute_composite_metrics(prob, shap_vals, np.broadcast_to(attn, shap_vals.shape))
                        repo_summary = compute_repo_health_and_debt(comp["R_file"])
                        print(f"\nSample Fold-{fold_idx + 1} Composite Metrics: H_repo={repo_summary['H_repo']} | C_debt=${repo_summary['C_debt_usd']:.2f} | TreeSHAP_latency={lat_ms:.3f} ms/file")

    rows = []
    for name, fold_metrics in scores.items():
        arr = np.mean(fold_metrics, axis=0)
        rows.append({
            "Model": name,
            "Accuracy": round(float(arr[0]), 4),
            "Precision": round(float(arr[1]), 4),
            "Recall": round(float(arr[2]), 4),
            "F1-Score": round(float(arr[3]), 4),
            "AUC-ROC": round(float(arr[4]), 4),
        })
    print(f"Mean TreeSHAP Attribution Latency: {np.mean(treeshap_latencies):.3f} ms/sample")
    return pd.DataFrame(rows).sort_values("AUC-ROC", ascending=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Explainable AI Defect Detection & Code Quality Pipeline")
    parser.add_argument("--csv", type=str, default=None, help="Path to harmonized defect dataset CSV with 'defects' target column.")
    parser.add_argument("--demo", action="store_true", help="Run self-contained synthetic 35-feature demonstration & AST self-audit.")
    args = parser.parse_args()

    # Self-audit AST metrics on this module
    with open(__file__, "r", encoding="utf-8") as fh:
        ast_stats = extract_ast_features_from_source(fh.read())
    print("AST Self-Inspection Metrics (xai_defect_framework.py):", ast_stats)

    if args.csv:
        raw = pd.read_csv(args.csv)
        target_col = "defects" if "defects" in raw.columns else raw.columns[-1]
        y = raw[target_col].astype(int).values
        X_df = raw.drop(columns=[target_col]).select_dtypes(include=[np.number])
        print(f"Loaded CSV dataset: {X_df.shape[0]} modules, {X_df.shape[1]} features")
    else:
        print("Running synthetic 35-feature multimodal demonstration (use --csv <path> for NASA/Eclipse/Apache CSVs)...")
        X_df, y = make_synthetic_benchmark(n_samples=600, seed=42)

    results = run_cv_benchmark(X_df, y, n_splits=10, seed=42)
    print("\n10-Fold Stratified Cross-Validation Results:")
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
