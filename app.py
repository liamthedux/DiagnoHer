"""DiagnoHer — AI-Powered Breast Cancer Detection Web Application.

Owner: Wayne Mitaki Omwoyo (Member 5 — UI/UX & Deployment Developer)
Course: SCS 3307: Artificial Intelligence Application (University of Nairobi, Group 3)
"""
from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import time

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent
MODEL_PATH = ROOT_DIR / "best_model.joblib"
METADATA_PATH = ROOT_DIR / "docs" / "best_model_metadata.json"
COMPARISON_PATH = ROOT_DIR / "docs" / "model_comparison.csv"
IMPORTANCE_PATH = ROOT_DIR / "docs" / "ensemble_feature_importance.csv"
TRAIN_PATH = ROOT_DIR / "data" / "train.csv"
TEST_PATH = ROOT_DIR / "data" / "test.csv"
FIGURES_DIR = ROOT_DIR / "figures"

DEFAULT_CLINICAL_NOTICE = (
    "Academic decision-support prototype only; not a medical diagnosis or "
    "replacement for qualified clinical review or biopsy."
)

GENERALIZABILITY_NOTICE = (
    "Dataset limitation: The model was trained on the historical Wisconsin Diagnostic "
    "Breast Cancer (WDBC) cohort (569 samples). Predictions should not be assumed to "
    "generalize to Kenyan or other local clinical populations without local validation "
    "and retraining."
)


# ---------------------------------------------------------------------------
# Artifact loading (cached)
# ---------------------------------------------------------------------------
@st.cache_resource
def load_model(path: Path):
    """Load the serialized StandardScaler + Classifier pipeline."""
    pipeline = joblib.load(path)
    # Compatibility guard: best_model.joblib was serialized with scikit-learn 1.8.0,
    # where LogisticRegression no longer stores the deprecated `multi_class` attribute.
    estimator = pipeline.named_steps.get("model") if hasattr(pipeline, "named_steps") else None
    if estimator is not None and not hasattr(estimator, "multi_class"):
        estimator.multi_class = "auto"
    return pipeline


@st.cache_data
def load_metadata(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_reference_data(feature_names: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load train/test splits and compute training feature bounds for validation."""
    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)
    bounds = train_df[feature_names].agg(["min", "median", "max", "mean", "std"]).T
    return train_df, test_df, bounds


@st.cache_data
def load_optional_csv(path: Path) -> pd.DataFrame | None:
    if path.exists():
        return pd.read_csv(path)
    return None


# ---------------------------------------------------------------------------
# Core inference, validation, and interpretability helpers
# ---------------------------------------------------------------------------
def format_feature_label(name: str) -> str:
    return name.replace("_", " ").title()


def get_feature_groups(feature_names: list[str]) -> dict[str, list[str]]:
    return {
        "Mean (10)": [f for f in feature_names if f.startswith("mean_")],
        "Standard Error (10)": [f for f in feature_names if f.endswith("_error")],
        "Worst / Largest (10)": [f for f in feature_names if f.startswith("worst_")],
    }


def check_out_of_range(row_values: dict[str, float], bounds: pd.DataFrame) -> list[str]:
    """Flag features outside the observed training-set [min, max] interval."""
    flagged = []
    for feat, val in row_values.items():
        low = float(bounds.loc[feat, "min"])
        high = float(bounds.loc[feat, "max"])
        if val < low or val > high:
            flagged.append(f"`{feat}` ({val:.4g}; train range {low:.4g}–{high:.4g})")
    return flagged


def predict_single(
    pipeline,
    input_values: dict[str, float],
    feature_names: list[str],
    threshold: float = 0.5,
) -> dict:
    """Run real-time inference on a single 30-feature sample."""
    input_df = pd.DataFrame([[float(input_values[f]) for f in feature_names]], columns=feature_names)
    t0 = time.perf_counter()
    probs = pipeline.predict_proba(input_df)[0]
    latency_ms = (time.perf_counter() - t0) * 1000.0

    prob_benign = float(probs[0])
    prob_malignant = float(probs[1])
    pred_class = 1 if prob_malignant >= threshold else 0
    pred_label = "Malignant" if pred_class == 1 else "Benign"

    return {
        "input_df": input_df,
        "pred_class": pred_class,
        "pred_label": pred_label,
        "prob_benign": prob_benign,
        "prob_malignant": prob_malignant,
        "latency_ms": latency_ms,
    }


def compute_local_contributions(pipeline, input_df: pd.DataFrame, feature_names: list[str]) -> pd.DataFrame | None:
    """Compute exact standardized linear contributions (w_j * z_j) for Logistic Regression."""
    if not hasattr(pipeline, "named_steps"):
        return None
    scaler = pipeline.named_steps.get("scaler")
    model = pipeline.named_steps.get("model")
    if scaler is None or model is None or not hasattr(model, "coef_"):
        return None

    z_vals = scaler.transform(input_df)[0]
    coefs = model.coef_[0]
    contributions = z_vals * coefs
    df = pd.DataFrame(
        {
            "Feature": feature_names,
            "Input Value": input_df.iloc[0].values,
            "Z-Score": z_vals,
            "Weight": coefs,
            "Contribution": contributions,
            "AbsContribution": np.abs(contributions),
        }
    ).sort_values("AbsContribution", ascending=False)
    return df


def validate_batch_csv(
    df: pd.DataFrame,
    feature_names: list[str],
    bounds: pd.DataFrame,
) -> tuple[bool, list[str], list[str], pd.DataFrame | None]:
    """Validate uploaded CSV schema, numeric types, missing/negative values, and ranges."""
    errors: list[str] = []
    warnings: list[str] = []

    if df.empty:
        errors.append("The uploaded CSV file contains 0 rows.")
        return False, errors, warnings, None

    missing_cols = [c for c in feature_names if c not in df.columns]
    if missing_cols:
        errors.append(
            f"Missing {len(missing_cols)} required feature column(s): "
            + ", ".join(missing_cols[:8])
            + (" ..." if len(missing_cols) > 8 else "")
        )
        return False, errors, warnings, None

    X = df[feature_names].copy()

    non_numeric_cols = []
    for col in feature_names:
        coerced = pd.to_numeric(X[col], errors="coerce")
        if coerced.isna().sum() > X[col].isna().sum():
            non_numeric_cols.append(col)
        X[col] = coerced

    if non_numeric_cols:
        errors.append(
            "Non-numeric values detected in column(s): " + ", ".join(non_numeric_cols[:8])
        )

    na_count = int(X.isna().sum().sum())
    if na_count > 0:
        errors.append(
            f"Found {na_count} missing/NaN cell(s) across the 30 required feature columns. "
            "Fill or remove incomplete rows before uploading."
        )

    if errors:
        return False, errors, warnings, None

    neg_count = int((X < 0).sum().sum())
    if neg_count > 0:
        errors.append(
            f"Found {neg_count} negative measurement(s). All 30 WDBC cell nucleus features must be >= 0."
        )
        return False, errors, warnings, None

    out_of_range_cols = 0
    for col in feature_names:
        low = float(bounds.loc[col, "min"])
        high = float(bounds.loc[col, "max"])
        if ((X[col] < low) | (X[col] > high)).any():
            out_of_range_cols += 1
    if out_of_range_cols > 0:
        warnings.append(
            f"{out_of_range_cols} feature column(s) contain values outside the training-set "
            "min/max range. Predictions were still generated, as extreme measurements can occur in clinical cases."
        )

    return True, errors, warnings, X


# ---------------------------------------------------------------------------
# Charts (Matplotlib — matches project stack without extra dependencies)
# ---------------------------------------------------------------------------
def plot_probability_gauge(prob_malignant: float, threshold: float = 0.5):
    fig, ax = plt.subplots(figsize=(7.2, 1.55))
    ax.barh([0], [1.0], color="#e9eef5", height=0.45, edgecolor="#cbd5e1")
    bar_color = "#c0392b" if prob_malignant >= threshold else "#1e8449"
    ax.barh([0], [prob_malignant], color=bar_color, height=0.45)
    ax.axvline(threshold, color="#1f2937", linestyle="--", linewidth=1.6, label=f"Threshold ({threshold:.2f})")

    ax.set_xlim(0, 1)
    ax.set_yticks([])
    ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(["0%\n(Benign)", "25%", "50%\n(Cutoff)", "75%", "100%\n(Malignant)"], fontsize=9)
    ax.set_title(f"Malignant Probability Gauge: {prob_malignant * 100:.2f}%", fontsize=11, fontweight="bold", pad=8)
    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    return fig


def plot_local_contributions(contrib_df: pd.DataFrame, top_n: int = 10):
    subset = contrib_df.head(top_n).sort_values("Contribution", ascending=True)
    colors = ["#c0392b" if v > 0 else "#2471a3" for v in subset["Contribution"]]

    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    ax.barh(subset["Feature"], subset["Contribution"], color=colors)
    ax.axvline(0, color="#374151", linewidth=1.0)
    ax.set_xlabel("Standardized Log-Odds Contribution  (Red = Malignant, Blue = Benign)", fontsize=9)
    ax.set_title(f"Top {top_n} Contributing Features for This Sample", fontsize=11, fontweight="bold")
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    return fig


def plot_global_lr_coefficients(pipeline, feature_names: list[str], top_n: int = 15):
    model = pipeline.named_steps["model"]
    coef_df = pd.DataFrame(
        {"Feature": feature_names, "Coefficient": model.coef_[0], "Abs": np.abs(model.coef_[0])}
    ).nlargest(top_n, "Abs").sort_values("Coefficient", ascending=True)
    colors = ["#c0392b" if v > 0 else "#2471a3" for v in coef_df["Coefficient"]]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(coef_df["Feature"], coef_df["Coefficient"], color=colors)
    ax.axvline(0, color="#374151", linewidth=1.0)
    ax.set_xlabel("Standardized Logistic Regression Coefficient")
    ax.set_title(f"Selected Model (Logistic Regression): Top {top_n} Feature Weights")
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Session state helpers
# ---------------------------------------------------------------------------
def init_session_state(feature_names: list[str], bounds: pd.DataFrame) -> None:
    if "session_log" not in st.session_state:
        st.session_state["session_log"] = []
    if "sample_name_input" not in st.session_state:
        st.session_state["sample_name_input"] = "Training Median"
    for feat in feature_names:
        key = f"feat_{feat}"
        if key not in st.session_state:
            st.session_state[key] = float(bounds.loc[feat, "median"])


def apply_preset(row_series: pd.Series, feature_names: list[str], preset_label: str) -> None:
    for feat in feature_names:
        st.session_state[f"feat_{feat}"] = float(row_series[feat])
    st.session_state["sample_name_input"] = preset_label


def append_log_entry(
    mode: str,
    sample_ref: str,
    prediction: str,
    malignant_prob: float | str,
    latency_ms: float,
    notes: str = "",
) -> None:
    st.session_state["session_log"].insert(
        0,
        {
            "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "Mode": mode,
            "Sample Reference": sample_ref,
            "Prediction": prediction,
            "Malignant Probability": (
                f"{malignant_prob * 100:.2f}%" if isinstance(malignant_prob, float) else malignant_prob
            ),
            "Latency (ms)": round(latency_ms, 2),
            "Notes": notes,
        },
    )


# ---------------------------------------------------------------------------
# Main Streamlit UI
# ---------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(
        page_title="DiagnoHer — Breast Cancer Detection Prototype",
        page_icon="🩺",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    missing_files = [
        str(p.relative_to(ROOT_DIR))
        for p in [MODEL_PATH, METADATA_PATH, TRAIN_PATH, TEST_PATH]
        if not p.exists()
    ]
    if missing_files:
        st.error(
            "Required project artifact(s) not found: "
            + ", ".join(missing_files)
            + ". Run from the DiagnoHer repository root."
        )
        st.stop()

    pipeline = load_model(MODEL_PATH)
    metadata = load_metadata(METADATA_PATH)
    feature_names: list[str] = metadata["feature_names"]
    threshold: float = float(metadata.get("prediction_threshold", 0.5))
    clinical_notice: str = metadata.get("clinical_notice", DEFAULT_CLINICAL_NOTICE)

    _, test_df, bounds = load_reference_data(feature_names)
    init_session_state(feature_names, bounds)

    # Sidebar: model summary & clinical safeguards
    with st.sidebar:
        st.title("DiagnoHer")
        st.caption("SCS 3307 — University of Nairobi (Group 3)")
        st.divider()

        st.subheader("Active Model")
        metrics = metadata.get("held_out_test_metrics", {})
        st.markdown(f"**Algorithm:** {metadata.get('selected_model', 'Logistic Regression')}")
        st.markdown(f"**Decision Threshold:** `{threshold:.2f}`")
        st.markdown(f"**Features:** `{len(feature_names)}` digitized FNA nuclei metrics")

        c1, c2 = st.columns(2)
        c1.metric("Test Recall", f"{metrics.get('Recall (Sensitivity)', 0) * 100:.2f}%")
        c2.metric("ROC-AUC", f"{metrics.get('ROC-AUC', 0):.4f}")
        c3, c4 = st.columns(2)
        c3.metric("Specificity", f"{metrics.get('Specificity', 0) * 100:.1f}%")
        c4.metric("False Neg.", f"{metrics.get('FN', 0)} / {metrics.get('FN', 0) + metrics.get('TP', 0)}")

        st.divider()
        st.subheader("Clinical Safeguard")
        st.warning(clinical_notice)
        st.caption(GENERALIZABILITY_NOTICE)

    # Main header & prominent disclaimer
    st.title("DiagnoHer: AI-Powered Breast Cancer Detection Prototype")
    st.markdown(
        "Real-time supervised machine learning decision-support tool for classifying breast "
        "masses (**Benign** vs. **Malignant**) from 30 quantitative Fine-Needle Aspirate (FNA) "
        "cell nucleus measurements."
    )
    st.warning(f"**Clinical Disclaimer:** {clinical_notice}")

    tab_single, tab_batch, tab_model, tab_log = st.tabs(
        [
            "Single-Case Prediction",
            "Batch CSV Upload",
            "Model Evaluation & Insights",
            "Session Log",
        ]
    )

    # -----------------------------------------------------------------------
    # TAB 1: Manual Input (Single-Case Prediction)
    # -----------------------------------------------------------------------
    with tab_single:
        st.subheader("Enter 30 FNA Cell Nucleus Measurements")

        benign_row = test_df[test_df["diagnosis"] == 0].iloc[0]
        malignant_row = test_df[test_df["diagnosis"] == 1].iloc[0]
        test_probs = pipeline.predict_proba(test_df[feature_names])[:, 1]
        mal_mask = test_df["diagnosis"] == 1
        borderline_idx = test_df.index[mal_mask][np.argmin(test_probs[mal_mask])]
        borderline_row = test_df.loc[borderline_idx]

        st.markdown("**Quick-Load Presets (from held-out `data/test.csv`):**")
        p1, p2, p3, p4 = st.columns(4)
        if p1.button("Load Benign Sample", width="stretch"):
            apply_preset(benign_row, feature_names, "Test Sample (Benign)")
        if p2.button("Load Malignant Sample", width="stretch"):
            apply_preset(malignant_row, feature_names, "Test Sample (Malignant)")
        if p3.button("Load Borderline Case", width="stretch"):
            apply_preset(borderline_row, feature_names, "Test Sample (Borderline Malignant)")
        if p4.button("Reset to Medians", width="stretch"):
            apply_preset(bounds["median"], feature_names, "Training Median")

        control_col1, control_col2 = st.columns([2, 3])
        input_mode = control_col1.radio(
            "Input Control Style",
            options=["Interactive Sliders", "Exact Numeric Fields"],
            horizontal=True,
        )
        sample_name = control_col2.text_input(
            "Optional Sample ID / Reference (for Session Log)",
            key="sample_name_input",
        )

        groups = get_feature_groups(feature_names)
        group_tabs = st.tabs(list(groups.keys()))

        current_inputs: dict[str, float] = {}
        for g_tab, (group_name, group_feats) in zip(group_tabs, groups.items()):
            with g_tab:
                cols = st.columns(2)
                for i, feat in enumerate(group_feats):
                    f_min = float(bounds.loc[feat, "min"])
                    f_max = float(bounds.loc[feat, "max"])
                    span = max(f_max - f_min, 1e-4)
                    slider_max = round(f_max * 1.5, 6)
                    step = max(round(span / 200.0, 6), 0.0001)
                    fmt = "%.5f" if f_max < 1.0 else "%.3f"
                    label = format_feature_label(feat)
                    help_text = (
                        f"Feature: `{feat}` | Train range: {f_min:.5g} – {f_max:.5g} "
                        f"| Median: {bounds.loc[feat, 'median']:.5g}"
                    )
                    key = f"feat_{feat}"
                    with cols[i % 2]:
                        if input_mode == "Interactive Sliders":
                            val = st.slider(
                                label,
                                min_value=0.0,
                                max_value=float(max(slider_max, st.session_state[key])),
                                step=float(step),
                                format=fmt,
                                key=key,
                                help=help_text,
                            )
                        else:
                            val = st.number_input(
                                label,
                                min_value=0.0,
                                step=float(step),
                                format=fmt,
                                key=key,
                                help=help_text,
                            )
                        current_inputs[feat] = float(val)

        st.divider()
        run_clicked = st.button("Run Diagnosis Prediction", type="primary", width="stretch")

        if run_clicked:
            flagged = check_out_of_range(current_inputs, bounds)
            result = predict_single(pipeline, current_inputs, feature_names, threshold=threshold)
            ref_label = sample_name.strip() or "Manual Input"
            st.session_state["last_single_result"] = {
                "result": result,
                "flagged": flagged,
                "sample_name": ref_label,
            }
            append_log_entry(
                mode="Manual",
                sample_ref=ref_label,
                prediction=f"{result['pred_label']} ({result['pred_class']})",
                malignant_prob=result["prob_malignant"],
                latency_ms=result["latency_ms"],
                notes=(f"{len(flagged)} feature(s) outside train range" if flagged else "All within train range"),
            )

        if "last_single_result" in st.session_state:
            saved = st.session_state["last_single_result"]
            res = saved["result"]
            flagged = saved["flagged"]

            st.subheader(f"Prediction Result — {saved['sample_name']}")
            if flagged:
                st.warning(
                    f"**Range Validation Notice:** {len(flagged)} feature(s) fall outside the "
                    f"WDBC training distribution: " + "; ".join(flagged[:5])
                    + (" ..." if len(flagged) > 5 else "")
                )

            if res["pred_class"] == 1:
                st.error(
                    f"**Predicted Classification: MALIGNANT (Class 1)**  \n"
                    f"Estimated Malignant Probability: **{res['prob_malignant'] * 100:.2f}%** "
                    f"(Threshold: {threshold * 100:.0f}%)"
                )
            else:
                st.success(
                    f"**Predicted Classification: BENIGN (Class 0)**  \n"
                    f"Estimated Benign Probability: **{res['prob_benign'] * 100:.2f}%** "
                    f"| Malignant Probability: **{res['prob_malignant'] * 100:.2f}%**"
                )

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Prediction", res["pred_label"])
            m2.metric("P(Malignant)", f"{res['prob_malignant'] * 100:.2f}%")
            m3.metric("P(Benign)", f"{res['prob_benign'] * 100:.2f}%")
            m4.metric("Inference Time", f"{res['latency_ms']:.2f} ms")

            gauge_fig = plot_probability_gauge(res["prob_malignant"], threshold=threshold)
            st.pyplot(gauge_fig)
            plt.close(gauge_fig)

            contrib_df = compute_local_contributions(pipeline, res["input_df"], feature_names)
            if contrib_df is not None:
                st.subheader("Top Contributing Features (This Sample)")
                st.caption(
                    "Computed directly from the fitted StandardScaler + Logistic Regression pipeline "
                    "(standardized feature value × learned weight). Note that radius, perimeter, and area "
                    "measurements are strongly correlated, so individual weights should be read together."
                )
                contrib_fig = plot_local_contributions(contrib_df, top_n=10)
                st.pyplot(contrib_fig)
                plt.close(contrib_fig)

                with st.expander("View Full 30-Feature Contribution Table"):
                    display_df = contrib_df[["Feature", "Input Value", "Z-Score", "Weight", "Contribution"]].copy()
                    st.dataframe(display_df, width="stretch", hide_index=True)

            st.info(f"**Reminder:** {clinical_notice}")

    # -----------------------------------------------------------------------
    # TAB 2: Batch CSV Upload
    # -----------------------------------------------------------------------
    with tab_batch:
        st.subheader("Batch Classification via CSV Upload")
        st.markdown(
            "Upload a CSV file containing the exact **30 WDBC feature columns** (in any order; "
            "the app automatically aligns columns to the trained pipeline schema). "
            "An optional `diagnosis` column (`1` = Malignant, `0` = Benign) may be included to verify accuracy."
        )

        dl1, dl2 = st.columns(2)
        template_csv = test_df[feature_names].head(10).to_csv(index=False).encode("utf-8")
        dl1.download_button(
            "Download 10-Row Sample CSV (Features Only)",
            data=template_csv,
            file_name="diagnoher_sample_batch.csv",
            mime="text/csv",
            width="stretch",
        )
        full_test_csv = test_df.to_csv(index=False).encode("utf-8")
        dl2.download_button(
            "Download Held-Out Test CSV (114 Rows + Labels)",
            data=full_test_csv,
            file_name="diagnoher_test_with_labels.csv",
            mime="text/csv",
            width="stretch",
        )

        uploaded = st.file_uploader("Upload CSV file for batch prediction", type=["csv"])
        if uploaded is not None:
            try:
                raw_df = pd.read_csv(uploaded)
            except Exception as exc:
                st.error(f"Unable to parse CSV file: {exc}")
                raw_df = None

            if raw_df is not None:
                is_valid, errors, warnings_list, X_batch = validate_batch_csv(raw_df, feature_names, bounds)
                for err in errors:
                    st.error(err)
                for warn in warnings_list:
                    st.warning(warn)

                if is_valid and X_batch is not None:
                    t0 = time.perf_counter()
                    probs = pipeline.predict_proba(X_batch)
                    latency_ms = (time.perf_counter() - t0) * 1000.0

                    prob_mal = probs[:, 1]
                    prob_ben = probs[:, 0]
                    preds = (prob_mal >= threshold).astype(int)
                    labels = np.where(preds == 1, "Malignant", "Benign")

                    out_df = raw_df.copy()
                    out_df["predicted_class"] = preds
                    out_df["predicted_label"] = labels
                    out_df["malignant_probability"] = np.round(prob_mal, 4)
                    out_df["benign_probability"] = np.round(prob_ben, 4)

                    n_total = len(out_df)
                    n_mal = int((preds == 1).sum())
                    n_ben = int((preds == 0).sum())

                    upload_sig = f"{uploaded.name}:{uploaded.size}:{n_total}"
                    if st.session_state.get("last_logged_batch") != upload_sig:
                        append_log_entry(
                            mode="Batch CSV",
                            sample_ref=f"{uploaded.name} ({n_total} rows)",
                            prediction=f"{n_mal} Malignant, {n_ben} Benign",
                            malignant_prob=f"Mean {prob_mal.mean() * 100:.2f}%",
                            latency_ms=latency_ms,
                            notes=(f"{len(warnings_list)} range warning(s)" if warnings_list else "Validated OK"),
                        )
                        st.session_state["last_logged_batch"] = upload_sig

                    st.success(f"Batch prediction completed for **{n_total}** sample(s) in **{latency_ms:.2f} ms**.")

                    b1, b2, b3, b4 = st.columns(4)
                    b1.metric("Total Samples", n_total)
                    b2.metric("Predicted Malignant", n_mal)
                    b3.metric("Predicted Benign", n_ben)
                    b4.metric("Inference Time", f"{latency_ms:.2f} ms")

                    if "diagnosis" in raw_df.columns:
                        y_true_num = pd.to_numeric(raw_df["diagnosis"], errors="coerce")
                        if y_true_num.notna().all() and set(y_true_num.astype(int).unique()).issubset({0, 1}):
                            y_true = y_true_num.astype(int).values
                            tp = int(((y_true == 1) & (preds == 1)).sum())
                            fn = int(((y_true == 1) & (preds == 0)).sum())
                            tn = int(((y_true == 0) & (preds == 0)).sum())
                            fp = int(((y_true == 0) & (preds == 1)).sum())
                            acc = (tp + tn) / n_total
                            rec = tp / (tp + fn) if (tp + fn) else 0.0
                            spec = tn / (tn + fp) if (tn + fp) else 0.0
                            prec = tp / (tp + fp) if (tp + fp) else 0.0

                            st.markdown("**Ground-Truth Verification (`diagnosis` column detected):**")
                            v1, v2, v3, v4 = st.columns(4)
                            v1.metric("Accuracy", f"{acc * 100:.2f}%")
                            v2.metric("Recall (Sensitivity)", f"{rec * 100:.2f}%")
                            v3.metric("Specificity", f"{spec * 100:.2f}%")
                            v4.metric("Precision", f"{prec * 100:.2f}%")
                            st.caption(f"Confusion counts — TN: {tn} | FP: {fp} | FN: {fn} | TP: {tp}")

                    st.dataframe(
                        out_df[
                            ["predicted_label", "predicted_class", "malignant_probability", "benign_probability"]
                            + [c for c in feature_names[:6]]
                        ],
                        width="stretch",
                    )

                    result_bytes = out_df.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        "Download Full Predictions CSV",
                        data=result_bytes,
                        file_name=f"diagnoher_predictions_{uploaded.name}",
                        mime="text/csv",
                        type="primary",
                        width="stretch",
                    )

    # -----------------------------------------------------------------------
    # TAB 3: Model Evaluation & Global Interpretability
    # -----------------------------------------------------------------------
    with tab_model:
        st.subheader("Benchmark Comparison & Model Selection")
        st.markdown(
            f"**Selected Production Model:** `{metadata.get('selected_model')}`  \n"
            f"**Selection Rule:** {metadata.get('selection_rule')}  \n"
            f"**Best Hyperparameters:** `{json.dumps(metadata.get('best_parameters', {}))}`"
        )

        comp_df = load_optional_csv(COMPARISON_PATH)
        if comp_df is not None:
            st.markdown("**4-Model Held-Out Test Comparison (`docs/model_comparison.csv`):**")
            st.dataframe(comp_df, width="stretch", hide_index=True)

        st.divider()
        st.subheader("Global Feature Importance")
        col_left, col_right = st.columns(2)
        with col_left:
            lr_fig = plot_global_lr_coefficients(pipeline, feature_names, top_n=15)
            st.pyplot(lr_fig)
            plt.close(lr_fig)

        with col_right:
            imp_img = FIGURES_DIR / "ensemble_feature_importance.png"
            if imp_img.exists():
                st.image(str(imp_img), caption="Random Forest & Gradient Boosting Top 15 Features", width="stretch")
            else:
                imp_df = load_optional_csv(IMPORTANCE_PATH)
                if imp_df is not None:
                    st.dataframe(imp_df.head(20), width="stretch", hide_index=True)

        st.divider()
        st.subheader("Held-Out Test Diagnostic Curves")
        fig_col1, fig_col2 = st.columns(2)
        cm_img = FIGURES_DIR / "model_confusion_matrices.png"
        roc_img = FIGURES_DIR / "model_comparison_roc.png"
        if cm_img.exists():
            fig_col1.image(str(cm_img), caption="Held-Out Test Confusion Matrices (All 4 Models)", width="stretch")
        if roc_img.exists():
            fig_col2.image(str(roc_img), caption="Held-Out Test ROC Curve Comparison", width="stretch")

    # -----------------------------------------------------------------------
    # TAB 4: Prediction Session Log
    # -----------------------------------------------------------------------
    with tab_log:
        st.subheader("Prediction Session Log")
        st.markdown(
            "Every single-case and batch prediction run in this browser session is recorded "
            "below for verification and auditability."
        )

        logs = st.session_state["session_log"]
        st.metric("Total Logged Prediction Runs", len(logs))
        if not logs:
            st.info("No predictions logged yet in this session. Run a manual or batch prediction to populate this table.")
        else:
            log_df = pd.DataFrame(logs)
            st.dataframe(log_df, width="stretch", hide_index=True)

            l1, l2 = st.columns(2)
            l1.download_button(
                "Export Session Log (CSV)",
                data=log_df.to_csv(index=False).encode("utf-8"),
                file_name=f"diagnoher_session_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
                width="stretch",
            )
            if l2.button("Clear Session Log", width="stretch"):
                st.session_state["session_log"] = []
                st.session_state.pop("last_logged_batch", None)
                st.rerun()


if __name__ == "__main__":
    main()
