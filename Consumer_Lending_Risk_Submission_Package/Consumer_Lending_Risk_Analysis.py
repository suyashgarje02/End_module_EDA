#!/usr/bin/env python3
"""Consumer Lending Risk Insights Through Data-Driven Analytics

Reproducible applicant-level EDA and statistical testing pipeline.

Inputs (default Google Colab paths):
  credit_risk_applicants.csv
  credit_risk_previous_loans.csv
  credit_risk_metadata.csv

Outputs:
  processed/credit_risk_analysis_base.csv
  processed/previous_loan_features.csv
  reports/*.csv, reports/run_summary.json
  visualizations/*.png

Example in Google Colab:
  from google.colab import drive
  drive.mount('/content/drive')
  !python /content/drive/MyDrive/Consumer_Lending_Risk_Project/Consumer_Lending_Risk_Analysis.py \
      --data-dir /content/drive/MyDrive/Resources \
      --output-dir /content/drive/MyDrive/Consumer_Lending_Risk_Project

The pipeline flags unusual values but does not automatically delete statistical outliers.
Missing values are retained unless a variable-specific transformation is required.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import chi2_contingency, mannwhitneyu
from statsmodels.stats.multitest import multipletests


# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------

APP_FILE = "credit_risk_applicants.csv"
PREV_FILE = "credit_risk_previous_loans.csv"
META_FILE = "credit_risk_metadata.csv"
DEFAULT_DATA_DIR = "/content/drive/MyDrive/Resources"
DEFAULT_OUTPUT_DIR = "/content/drive/MyDrive/Consumer_Lending_Risk_Project"
DEFAULT_CHUNK_SIZE = 100_000

APP_COLUMNS = [
    "SK_ID_CURR", "TARGET", "CODE_GENDER", "FLAG_OWN_CAR", "FLAG_OWN_REALTY",
    "CNT_CHILDREN", "AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY",
    "AMT_GOODS_PRICE", "NAME_EDUCATION_TYPE", "NAME_FAMILY_STATUS",
    "NAME_HOUSING_TYPE", "DAYS_BIRTH", "DAYS_EMPLOYED", "OCCUPATION_TYPE",
    "EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3",
]

PREV_COLUMNS = [
    "SK_ID_PREV", "SK_ID_CURR", "AMT_CREDIT", "AMT_APPLICATION",
    "AMT_DOWN_PAYMENT", "CNT_PAYMENT", "NAME_CONTRACT_STATUS",
]

NUMERICAL_COMPARISON_FEATURES = [
    "AGE_YEARS", "EMPLOYMENT_YEARS", "AMT_INCOME_TOTAL", "AMT_CREDIT",
    "AMT_ANNUITY", "EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3",
    "CREDIT_TO_INCOME_RATIO", "ANNUITY_TO_INCOME_RATIO",
]

CORRELATION_FEATURES = [
    "AGE_YEARS", "EMPLOYMENT_YEARS", "AMT_INCOME_TOTAL", "AMT_CREDIT",
    "AMT_ANNUITY", "AMT_GOODS_PRICE", "CREDIT_TO_INCOME_RATIO",
    "ANNUITY_TO_INCOME_RATIO", "EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3",
    "PREV_APP_COUNT", "PREV_APPROVAL_RATE", "PREV_REFUSAL_RATE",
    "PREV_AVG_CREDIT", "PREV_AVG_APPLICATION",
]

OUTLIER_FEATURES = [
    "AGE_YEARS", "EMPLOYMENT_YEARS", "AMT_INCOME_TOTAL", "AMT_CREDIT",
    "AMT_ANNUITY", "AMT_GOODS_PRICE", "CREDIT_TO_INCOME_RATIO",
    "ANNUITY_TO_INCOME_RATIO", "PREV_APP_COUNT", "PREV_AVG_CREDIT",
    "PREV_AVG_APPLICATION",
]

MANN_WHITNEY_FEATURES = [
    "AGE_YEARS", "EMPLOYMENT_YEARS", "AMT_INCOME_TOTAL", "AMT_CREDIT",
    "AMT_ANNUITY", "AMT_GOODS_PRICE", "CREDIT_TO_INCOME_RATIO",
    "ANNUITY_TO_INCOME_RATIO", "EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3",
    "PREV_APP_COUNT", "PREV_APPROVAL_RATE", "PREV_REFUSAL_RATE",
]

CATEGORICAL_FEATURES = [
    "CODE_GENDER", "FLAG_OWN_CAR", "FLAG_OWN_REALTY", "NAME_EDUCATION_TYPE",
    "NAME_FAMILY_STATUS", "NAME_HOUSING_TYPE", "OCCUPATION_TYPE",
]

sns.set_theme(style="whitegrid", context="notebook")


# -----------------------------------------------------------------------------
# General utilities
# -----------------------------------------------------------------------------

def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def ensure_dirs(output_dir: Path) -> Dict[str, Path]:
    paths = {
        "root": output_dir,
        "processed": output_dir / "processed",
        "reports": output_dir / "reports",
        "visualizations": output_dir / "visualizations",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def save_csv(frame: pd.DataFrame, path: Path) -> None:
    frame.to_csv(path, index=False)
    logging.info("Saved %s", path)


def require_columns(actual: Iterable[str], required: Sequence[str], label: str) -> None:
    missing = sorted(set(required) - set(actual))
    if missing:
        raise ValueError(f"{label} is missing required columns: {missing}")


def safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    denominator = denominator.replace(0, np.nan)
    return numerator / denominator


def fdr_adjust(p_values: Sequence[float]) -> np.ndarray:
    """Benjamini-Hochberg FDR adjustment."""
    p = np.asarray(p_values, dtype=float)
    p = np.where(np.isfinite(p), p, 1.0)
    return multipletests(p, method="fdr_bh")[1]


def save_json(data: dict, path: Path) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, default=str)
    logging.info("Saved %s", path)


# -----------------------------------------------------------------------------
# Data loading and audit
# -----------------------------------------------------------------------------

def load_applicants(data_dir: Path) -> Tuple[pd.DataFrame, List[str]]:
    path = data_dir / APP_FILE
    if not path.exists():
        raise FileNotFoundError(f"Applicant file not found: {path}")

    # Read headers separately to validate the full source schema.
    full_header = pd.read_csv(path, nrows=0).columns.tolist()
    require_columns(full_header, ["SK_ID_CURR", "TARGET", "DAYS_BIRTH", "DAYS_EMPLOYED"], "Applicant CSV")

    selected = [col for col in APP_COLUMNS if col in full_header]
    require_columns(selected, ["SK_ID_CURR", "TARGET", "DAYS_BIRTH", "DAYS_EMPLOYED"], "Selected applicant columns")

    logging.info("Loading selected applicant columns (%d of %d)", len(selected), len(full_header))
    applicants = pd.read_csv(path, usecols=selected)
    logging.info("Applicants loaded: %s rows x %s selected columns", *applicants.shape)
    return applicants, full_header


def load_metadata(data_dir: Path) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    path = data_dir / META_FILE
    if not path.exists():
        logging.warning("Metadata file not found: %s", path)
        return None, None

    last_error = None
    for encoding in ("cp1252", "utf-8", "latin1"):
        try:
            metadata = pd.read_csv(path, encoding=encoding)
            logging.info("Metadata loaded with %s: %s", encoding, metadata.shape)
            return metadata, encoding
        except UnicodeDecodeError as exc:
            last_error = str(exc)
    raise UnicodeError(f"Could not decode metadata file. Last error: {last_error}")


def audit_applicants(applicants: pd.DataFrame, full_header: Sequence[str]) -> dict:
    duplicate_id_rows = int(applicants["SK_ID_CURR"].duplicated().sum())
    duplicate_full_rows = int(applicants.duplicated().sum())
    target_counts = applicants["TARGET"].value_counts(dropna=False).to_dict()
    target_rates = (applicants["TARGET"].value_counts(normalize=True, dropna=False) * 100).to_dict()

    # Missingness is evaluated on the selected analysis fields. The original file
    # has 122 fields; full schema length is still captured separately.
    missing_selected = applicants.isna().sum().sort_values(ascending=False)

    positive_employment = pd.to_numeric(applicants["DAYS_EMPLOYED"], errors="coerce") > 0
    sentinel_count = int((pd.to_numeric(applicants["DAYS_EMPLOYED"], errors="coerce") == 365243).sum())
    positive_count = int(positive_employment.sum())
    positive_non_sentinel_count = int((positive_employment & (pd.to_numeric(applicants["DAYS_EMPLOYED"], errors="coerce") != 365243)).sum())

    result = {
        "applicant_rows": int(len(applicants)),
        "applicant_selected_columns": int(applicants.shape[1]),
        "applicant_source_columns": int(len(full_header)),
        "unique_applicant_ids": int(applicants["SK_ID_CURR"].nunique()),
        "duplicate_applicant_id_rows": duplicate_id_rows,
        "duplicate_full_rows": duplicate_full_rows,
        "target_counts": {str(k): int(v) for k, v in target_counts.items()},
        "target_percentages": {str(k): float(v) for k, v in target_rates.items()},
        "positive_days_employed_count": positive_count,
        "positive_days_employed_non_sentinel_count": positive_non_sentinel_count,
        "days_employed_365243_sentinel_count": sentinel_count,
        "selected_columns_missing": {
            str(k): int(v) for k, v in missing_selected.items() if int(v) > 0
        },
    }
    return result


def build_previous_loan_features(
    data_dir: Path,
    applicant_ids: set,
    chunk_size: int,
) -> Tuple[pd.DataFrame, dict]:
    path = data_dir / PREV_FILE
    if not path.exists():
        raise FileNotFoundError(f"Previous-loan file not found: {path}")

    full_header = pd.read_csv(path, nrows=0).columns.tolist()
    require_columns(full_header, PREV_COLUMNS, "Previous-loan CSV")

    partial_aggregates: List[pd.DataFrame] = []
    previous_id_chunks: List[np.ndarray] = []
    total_rows = 0
    matched_rows = 0
    unmatched_rows = 0

    # Sums and valid counts are aggregated separately so chunk means are never
    # averaged incorrectly across chunks with different observation counts.
    for chunk_no, chunk in enumerate(
        pd.read_csv(path, usecols=PREV_COLUMNS, chunksize=chunk_size), start=1
    ):
        total_rows += len(chunk)
        if "SK_ID_PREV" in chunk.columns:
            previous_id_chunks.append(pd.to_numeric(chunk["SK_ID_PREV"], errors="coerce").dropna().to_numpy())

        chunk = chunk[chunk["SK_ID_CURR"].isin(applicant_ids)].copy()
        matched_rows += len(chunk)
        if chunk.empty:
            if chunk_no % 5 == 0:
                logging.info("Previous-loan chunks processed: %d", chunk_no)
            continue

        status = (
            chunk["NAME_CONTRACT_STATUS"].astype("string").str.strip().str.lower()
            .replace({"cancelled": "canceled", "unused_offer": "unused offer"})
        )
        chunk["_STATUS"] = status

        numeric_cols = ["AMT_CREDIT", "AMT_APPLICATION", "AMT_DOWN_PAYMENT", "CNT_PAYMENT"]
        for col in numeric_cols:
            chunk[col] = pd.to_numeric(chunk[col], errors="coerce")

        grouped = chunk.groupby("SK_ID_CURR", sort=False).agg(
            PREV_APP_COUNT=("SK_ID_PREV", "count"),
            PREV_CREDIT_SUM=("AMT_CREDIT", "sum"),
            PREV_CREDIT_VALID=("AMT_CREDIT", "count"),
            PREV_APPLICATION_SUM=("AMT_APPLICATION", "sum"),
            PREV_APPLICATION_VALID=("AMT_APPLICATION", "count"),
            PREV_DOWN_PAYMENT_SUM=("AMT_DOWN_PAYMENT", "sum"),
            PREV_DOWN_PAYMENT_VALID=("AMT_DOWN_PAYMENT", "count"),
            PREV_PAYMENT_SUM=("CNT_PAYMENT", "sum"),
            PREV_PAYMENT_VALID=("CNT_PAYMENT", "count"),
            PREV_STATUS_APPROVED=("_STATUS", lambda s: int((s == "approved").sum())),
            PREV_STATUS_CANCELED=("_STATUS", lambda s: int((s == "canceled").sum())),
            PREV_STATUS_REFUSED=("_STATUS", lambda s: int((s == "refused").sum())),
            PREV_STATUS_UNUSED_OFFER=("_STATUS", lambda s: int((s == "unused offer").sum())),
        )
        partial_aggregates.append(grouped.reset_index())

        if chunk_no % 5 == 0:
            logging.info("Previous-loan chunks processed: %d", chunk_no)

    if not partial_aggregates:
        raise ValueError("No previous-loan records matched the current applicant cohort.")

    partial = pd.concat(partial_aggregates, ignore_index=True)
    sum_cols = [c for c in partial.columns if c != "SK_ID_CURR"]
    features = partial.groupby("SK_ID_CURR", as_index=False)[sum_cols].sum()

    features["PREV_AVG_CREDIT"] = safe_divide(features["PREV_CREDIT_SUM"], features["PREV_CREDIT_VALID"])
    features["PREV_AVG_APPLICATION"] = safe_divide(features["PREV_APPLICATION_SUM"], features["PREV_APPLICATION_VALID"])
    features["PREV_AVG_DOWN_PAYMENT"] = safe_divide(features["PREV_DOWN_PAYMENT_SUM"], features["PREV_DOWN_PAYMENT_VALID"])
    features["PREV_AVG_PAYMENT_COUNT"] = safe_divide(features["PREV_PAYMENT_SUM"], features["PREV_PAYMENT_VALID"])
    features["PREV_APPROVAL_RATE"] = safe_divide(features["PREV_STATUS_APPROVED"], features["PREV_APP_COUNT"])
    features["PREV_REFUSAL_RATE"] = safe_divide(features["PREV_STATUS_REFUSED"], features["PREV_APP_COUNT"])

    # Retain the separately named count aliases used in the project analysis
    # table. They mirror the status-count columns by design.
    features["PREV_APPROVED_COUNT"] = features["PREV_STATUS_APPROVED"]
    features["PREV_REFUSED_COUNT"] = features["PREV_STATUS_REFUSED"]
    features["PREV_CANCELED_COUNT"] = features["PREV_STATUS_CANCELED"]
    features["PREV_UNUSED_OFFER_COUNT"] = features["PREV_STATUS_UNUSED_OFFER"]

    previous_ids = np.concatenate(previous_id_chunks) if previous_id_chunks else np.array([], dtype=float)
    previous_ids_unique = int(pd.Series(previous_ids).nunique()) if len(previous_ids) else 0

    audit = {
        "previous_loan_rows": int(total_rows),
        "previous_loan_source_columns": int(len(full_header)),
        "unique_previous_loan_ids": previous_ids_unique,
        "duplicate_previous_loan_id_rows": int(len(previous_ids) - previous_ids_unique),
        "matched_previous_loan_rows": int(matched_rows),
        "unmatched_previous_loan_rows": int(total_rows - matched_rows),
        "customers_with_previous_history": int(features["SK_ID_CURR"].nunique()),
        "status_totals": {
            "approved": int(features["PREV_STATUS_APPROVED"].sum()),
            "canceled": int(features["PREV_STATUS_CANCELED"].sum()),
            "refused": int(features["PREV_STATUS_REFUSED"].sum()),
            "unused_offer": int(features["PREV_STATUS_UNUSED_OFFER"].sum()),
        },
    }
    logging.info("Previous-loan aggregation complete: %s customers", len(features))
    return features, audit


def engineer_applicant_features(applicants: pd.DataFrame, previous_features: pd.DataFrame) -> pd.DataFrame:
    app = applicants.copy()
    for col in ["DAYS_BIRTH", "DAYS_EMPLOYED", "AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY"]:
        if col in app:
            app[col] = pd.to_numeric(app[col], errors="coerce")

    app["AGE_YEARS"] = -app["DAYS_BIRTH"] / 365.25

    # 365243 is a special sentinel, not an employment duration.
    app["EMPLOYMENT_SPECIAL_CODE"] = (app["DAYS_EMPLOYED"] == 365243).astype("int8")
    employment_days = app["DAYS_EMPLOYED"].replace(365243, np.nan)
    app["EMPLOYMENT_YEARS"] = -employment_days / 365.25

    app["CREDIT_TO_INCOME_RATIO"] = safe_divide(app["AMT_CREDIT"], app["AMT_INCOME_TOTAL"])
    app["ANNUITY_TO_INCOME_RATIO"] = safe_divide(app["AMT_ANNUITY"], app["AMT_INCOME_TOTAL"])

    merged = app.merge(
        previous_features,
        on="SK_ID_CURR",
        how="left",
        validate="one_to_one",
    )

    count_columns = [
        "PREV_APP_COUNT", "PREV_CREDIT_SUM", "PREV_CREDIT_VALID",
        "PREV_APPLICATION_SUM", "PREV_APPLICATION_VALID", "PREV_DOWN_PAYMENT_SUM",
        "PREV_DOWN_PAYMENT_VALID", "PREV_PAYMENT_SUM", "PREV_PAYMENT_VALID",
        "PREV_STATUS_APPROVED", "PREV_STATUS_CANCELED", "PREV_STATUS_REFUSED",
        "PREV_STATUS_UNUSED_OFFER", "PREV_APPROVED_COUNT", "PREV_REFUSED_COUNT",
        "PREV_CANCELED_COUNT", "PREV_UNUSED_OFFER_COUNT",
    ]
    for col in count_columns:
        if col in merged:
            merged[col] = merged[col].fillna(0)

    return merged


# -----------------------------------------------------------------------------
# EDA tables
# -----------------------------------------------------------------------------

def numerical_comparison(df: pd.DataFrame) -> pd.DataFrame:
    features = [c for c in NUMERICAL_COMPARISON_FEATURES if c in df.columns]
    rows = []
    for feature in features:
        for target, group in df.groupby("TARGET"):
            s = pd.to_numeric(group[feature], errors="coerce").dropna()
            rows.append({
                "Feature": feature,
                "TARGET": int(target),
                "Observations": int(s.size),
                "Mean": s.mean(),
                "Median": s.median(),
                "Std_Dev": s.std(),
            })
    return pd.DataFrame(rows)


def categorical_default_tables(df: pd.DataFrame, report_dir: Path) -> Dict[str, pd.DataFrame]:
    tables = {}
    for feature in CATEGORICAL_FEATURES:
        if feature not in df.columns:
            continue
        temp = df[[feature, "TARGET"]].copy()
        temp[feature] = temp[feature].fillna("Missing").astype(str)
        table = temp.groupby(feature).agg(
            Applicant_Count=("TARGET", "size"),
            Defaulters=("TARGET", "sum"),
            Default_Rate=("TARGET", "mean"),
        ).reset_index()
        table["Default_Rate"] *= 100
        table = table.sort_values("Default_Rate", ascending=False)
        tables[feature] = table
        save_csv(table, report_dir / f"default_rate_by_{feature.lower()}.csv")
    return tables


def multivariate_tables(df: pd.DataFrame, report_dir: Path) -> Dict[str, pd.DataFrame]:
    outputs: Dict[str, pd.DataFrame] = {}

    # Income x credit burden x TARGET (binary mean = default rate).
    temp = df[["AMT_INCOME_TOTAL", "CREDIT_TO_INCOME_RATIO", "TARGET"]].dropna().copy()
    temp["INCOME_GROUP"] = pd.qcut(temp["AMT_INCOME_TOTAL"], q=4, duplicates="drop")
    temp["CREDIT_BURDEN_GROUP"] = pd.qcut(temp["CREDIT_TO_INCOME_RATIO"], q=4, duplicates="drop")
    income_credit_rate = temp.pivot_table(
        index="INCOME_GROUP", columns="CREDIT_BURDEN_GROUP", values="TARGET",
        aggfunc="mean", observed=False,
    ) * 100
    income_credit_count = temp.pivot_table(
        index="INCOME_GROUP", columns="CREDIT_BURDEN_GROUP", values="TARGET",
        aggfunc="count", observed=False,
    )
    income_credit_rate.to_csv(report_dir / "income_x_credit_burden_default_rate.csv")
    income_credit_count.to_csv(report_dir / "income_x_credit_burden_counts.csv")
    outputs["income_credit_rate"] = income_credit_rate
    outputs["income_credit_count"] = income_credit_count

    # Age x occupation x TARGET; top 8 categories by frequency, including Missing.
    temp = df[["AGE_YEARS", "OCCUPATION_TYPE", "TARGET"]].dropna(subset=["AGE_YEARS"]).copy()
    temp["AGE_GROUP"] = pd.cut(
        temp["AGE_YEARS"], bins=[18, 25, 35, 45, 55, 70],
        labels=["18-25", "25-35", "35-45", "45-55", "55-70"], include_lowest=True,
    )
    temp["OCCUPATION_GROUP"] = temp["OCCUPATION_TYPE"].fillna("Missing").astype(str)
    top_occupations = temp["OCCUPATION_GROUP"].value_counts().head(8).index
    temp = temp[temp["OCCUPATION_GROUP"].isin(top_occupations)]
    age_occ_rate = temp.pivot_table(
        index="AGE_GROUP", columns="OCCUPATION_GROUP", values="TARGET",
        aggfunc="mean", observed=False,
    ) * 100
    age_occ_count = temp.pivot_table(
        index="AGE_GROUP", columns="OCCUPATION_GROUP", values="TARGET",
        aggfunc="count", observed=False,
    )
    age_occ_rate.to_csv(report_dir / "age_x_occupation_default_rate.csv")
    age_occ_count.to_csv(report_dir / "age_x_occupation_counts.csv")
    outputs["age_occupation_rate"] = age_occ_rate
    outputs["age_occupation_count"] = age_occ_count

    # Housing type x external score x TARGET. Counts are non-missing score counts.
    temp = df[["NAME_HOUSING_TYPE", "EXT_SOURCE_2", "TARGET"]].dropna(subset=["NAME_HOUSING_TYPE", "TARGET"]).copy()
    housing_score_mean = temp.pivot_table(
        index="NAME_HOUSING_TYPE", columns="TARGET", values="EXT_SOURCE_2", aggfunc="mean"
    )
    housing_score_count = temp.pivot_table(
        index="NAME_HOUSING_TYPE", columns="TARGET", values="EXT_SOURCE_2", aggfunc="count"
    )
    housing_score_mean.to_csv(report_dir / "housing_x_ext_source_2_mean.csv")
    housing_score_count.to_csv(report_dir / "housing_x_ext_source_2_counts.csv")
    outputs["housing_score_mean"] = housing_score_mean
    outputs["housing_score_count"] = housing_score_count

    # Previous history group: refusal history, other history, or no previous history.
    temp = df.copy()
    temp["PREVIOUS_RISK_GROUP"] = np.select(
        [
            temp["PREV_APP_COUNT"].fillna(0).eq(0),
            temp["PREV_STATUS_REFUSED"].fillna(0).gt(0),
        ],
        ["No previous history", "At least one previous refusal"],
        default="History, no refusals",
    )
    previous_risk = temp.groupby("PREVIOUS_RISK_GROUP").agg(
        Applicant_Count=("TARGET", "size"),
        Defaulters=("TARGET", "sum"),
        Default_Rate=("TARGET", "mean"),
    ).reset_index()
    previous_risk["Default_Rate"] *= 100
    previous_risk = previous_risk.sort_values("Default_Rate", ascending=False)
    save_csv(previous_risk, report_dir / "previous_loan_history_default_rate.csv")
    outputs["previous_risk"] = previous_risk

    return outputs


def correlation_tables(df: pd.DataFrame, report_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    features = [c for c in CORRELATION_FEATURES if c in df.columns]
    corr = df[features + ["TARGET"]].corr(numeric_only=True)
    corr.to_csv(report_dir / "correlation_matrix.csv")

    rows = []
    for feature in features:
        temp = df[[feature, "TARGET"]].dropna()
        rows.append({
            "Feature": feature,
            "Correlation_with_TARGET": temp[feature].corr(temp["TARGET"]),
            "Observations": int(len(temp)),
        })
    target_corr = pd.DataFrame(rows)
    target_corr["Absolute_Correlation"] = target_corr["Correlation_with_TARGET"].abs()
    target_corr = target_corr.sort_values("Absolute_Correlation", ascending=False)
    save_csv(target_corr, report_dir / "correlation_with_target.csv")
    return corr, target_corr


def outlier_tables(df: pd.DataFrame, report_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for feature in [c for c in OUTLIER_FEATURES if c in df.columns]:
        s = pd.to_numeric(df[feature], errors="coerce").dropna()
        if s.empty:
            continue
        q1, median, q3 = s.quantile([0.25, 0.50, 0.75])
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        mask = (s < lower) | (s > upper)
        rows.append({
            "Feature": feature,
            "Observations": int(len(s)),
            "Minimum": s.min(), "Q1": q1, "Median": median, "Q3": q3,
            "Maximum": s.max(), "Skewness": s.skew(),
            "Outlier_Count": int(mask.sum()),
            "Outlier_Percentage": float(mask.mean() * 100),
            "IQR_Lower_Limit": lower, "IQR_Upper_Limit": upper,
        })
    summary = pd.DataFrame(rows)
    save_csv(summary, report_dir / "outlier_summary.csv")

    comparison_rows = []
    for feature in [
        "AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY",
        "CREDIT_TO_INCOME_RATIO", "EMPLOYMENT_YEARS", "PREV_APP_COUNT",
    ]:
        if feature not in df.columns:
            continue
        temp = df[[feature, "TARGET"]].dropna().copy()
        q1, q3 = temp[feature].quantile([0.25, 0.75])
        iqr = q3 - q1
        is_outlier = (temp[feature] < q1 - 1.5 * iqr) | (temp[feature] > q3 + 1.5 * iqr)
        temp["Outlier_Group"] = np.where(is_outlier, "Potential Outlier", "Within IQR Limits")
        grouped = temp.groupby("Outlier_Group").agg(
            Applicant_Count=("TARGET", "size"),
            Defaulters=("TARGET", "sum"),
            Default_Rate=("TARGET", "mean"),
        ).reset_index()
        grouped["Default_Rate"] *= 100
        grouped["Feature"] = feature
        comparison_rows.append(grouped)
    comparison = pd.concat(comparison_rows, ignore_index=True)
    comparison = comparison[["Feature", "Outlier_Group", "Applicant_Count", "Defaulters", "Default_Rate"]]
    save_csv(comparison, report_dir / "outlier_group_default_comparison.csv")
    return summary, comparison


# -----------------------------------------------------------------------------
# Hypothesis tests
# -----------------------------------------------------------------------------

def run_mann_whitney_tests(df: pd.DataFrame) -> pd.DataFrame:
    results = []
    for feature in [c for c in MANN_WHITNEY_FEATURES if c in df.columns]:
        temp = df[[feature, "TARGET"]].dropna()
        defaulters = pd.to_numeric(temp.loc[temp["TARGET"] == 1, feature], errors="coerce").dropna()
        non_defaulters = pd.to_numeric(temp.loc[temp["TARGET"] == 0, feature], errors="coerce").dropna()
        if len(defaulters) == 0 or len(non_defaulters) == 0:
            continue
        test = mannwhitneyu(defaulters, non_defaulters, alternative="two-sided", method="auto")
        rank_biserial = (2 * test.statistic / (len(defaulters) * len(non_defaulters))) - 1
        results.append({
            "Feature": feature,
            "Non_Default_Count": int(len(non_defaulters)),
            "Default_Count": int(len(defaulters)),
            "Non_Default_Median": non_defaulters.median(),
            "Default_Median": defaulters.median(),
            "Median_Difference": defaulters.median() - non_defaulters.median(),
            "U_Statistic": float(test.statistic),
            "P_Value": float(test.pvalue),
            "Rank_Biserial": float(rank_biserial),
        })
    result = pd.DataFrame(results)
    result["Adjusted_P_Value"] = fdr_adjust(result["P_Value"])
    result["Significant"] = result["Adjusted_P_Value"] < 0.05
    return result.sort_values("Adjusted_P_Value")


def run_chi_square_tests(df: pd.DataFrame) -> pd.DataFrame:
    results = []
    for feature in [c for c in CATEGORICAL_FEATURES if c in df.columns]:
        temp = df[[feature, "TARGET"]].copy()
        temp[feature] = temp[feature].fillna("Missing").astype(str)
        counts = temp[feature].value_counts()
        rare = counts[counts < 100].index.tolist()
        valid = counts[counts >= 100].index
        temp = temp[temp[feature].isin(valid)]
        table = pd.crosstab(temp[feature], temp["TARGET"])
        chi2, p, dof, expected = chi2_contingency(table, correction=False)
        n = int(table.to_numpy().sum())
        dimension = min(table.shape[0] - 1, table.shape[1] - 1)
        cramers_v = math.sqrt(chi2 / (n * dimension)) if dimension > 0 else np.nan
        results.append({
            "Feature": feature,
            "Excluded_Categories": ", ".join(map(str, rare)) if rare else "None",
            "Excluded_Applicants": int(len(df) - n),
            "Observations_Tested": n,
            "Categories_Tested": int(table.shape[0]),
            "Chi_Square": float(chi2),
            "Degrees_of_Freedom": int(dof),
            "P_Value": float(p),
            "Cramers_V": float(cramers_v),
            "Minimum_Expected_Count": float(expected.min()),
            "Cells_Expected_Below_5": int((expected < 5).sum()),
        })
    result = pd.DataFrame(results)
    result["Adjusted_P_Value"] = fdr_adjust(result["P_Value"])
    result["Significant"] = result["Adjusted_P_Value"] < 0.05
    return result.sort_values("Adjusted_P_Value")


def global_test_summary(mann_whitney: pd.DataFrame, chi_square: pd.DataFrame) -> pd.DataFrame:
    numerical = mann_whitney[["Feature", "P_Value", "Rank_Biserial"]].copy()
    numerical["Test"] = "Mann-Whitney U"
    numerical["Effect_Size_Type"] = "Rank-biserial"
    numerical = numerical.rename(columns={"Rank_Biserial": "Effect_Size"})

    categorical = chi_square[["Feature", "P_Value", "Cramers_V"]].copy()
    categorical["Test"] = "Chi-square"
    categorical["Effect_Size_Type"] = "Cramer's V"
    categorical = categorical.rename(columns={"Cramers_V": "Effect_Size"})

    combined = pd.concat([numerical, categorical], ignore_index=True)
    combined["Global_Adjusted_P_Value"] = fdr_adjust(combined["P_Value"])
    combined["Significant"] = combined["Global_Adjusted_P_Value"] < 0.05
    return combined.sort_values("Global_Adjusted_P_Value")


def previous_history_chi_square(df: pd.DataFrame) -> pd.DataFrame:
    temp = df.copy()
    temp["PREVIOUS_RISK_GROUP"] = np.select(
        [
            temp["PREV_APP_COUNT"].fillna(0).eq(0),
            temp["PREV_STATUS_REFUSED"].fillna(0).gt(0),
        ],
        ["No previous history", "At least one previous refusal"],
        default="History, no refusals",
    )
    table = pd.crosstab(temp["PREVIOUS_RISK_GROUP"], temp["TARGET"])
    chi2, p, dof, expected = chi2_contingency(table, correction=False)
    n = int(table.to_numpy().sum())
    cramers_v = math.sqrt(chi2 / (n * min(table.shape[0] - 1, table.shape[1] - 1)))
    return pd.DataFrame([{
        "Test": "Chi-square: previous history group x TARGET",
        "Chi_Square": chi2,
        "Degrees_of_Freedom": dof,
        "P_Value": p,
        "Cramers_V": cramers_v,
        "Observations": n,
        "Minimum_Expected_Count": expected.min(),
        "Cells_Expected_Below_5": int((expected < 5).sum()),
    }])


def external_score_quartiles(df: pd.DataFrame, report_dir: Path) -> pd.DataFrame:
    score_features = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]
    outputs = []
    for feature in score_features:
        temp = df[[feature, "TARGET"]].dropna().copy()
        temp["SCORE_QUARTILE"] = pd.qcut(temp[feature], q=4, duplicates="drop")
        grouped = temp.groupby("SCORE_QUARTILE", observed=True).agg(
            Applicant_Count=("TARGET", "size"),
            Defaulters=("TARGET", "sum"),
            Default_Rate=("TARGET", "mean"),
        ).reset_index()
        grouped["Default_Rate"] *= 100
        for index, row in grouped.iterrows():
            interval = row["SCORE_QUARTILE"]
            outputs.append({
                "Feature": feature,
                "Quartile": f"Q{index + 1}",
                "Score_Range": f"{interval.left:.3f} - {interval.right:.3f}",
                "Applicant_Count": int(row["Applicant_Count"]),
                "Defaulters": int(row["Defaulters"]),
                "Default_Rate": float(row["Default_Rate"]),
            })
    result = pd.DataFrame(outputs)
    save_csv(result, report_dir / "external_score_quartile_default_rates.csv")
    return result


def external_score_missingness(df: pd.DataFrame, report_dir: Path) -> pd.DataFrame:
    rows = []
    for feature in ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]:
        temp = df[[feature, "TARGET"]].copy()
        temp["Score_Status"] = np.where(temp[feature].isna(), "Missing", "Available")
        grouped = temp.groupby("Score_Status").agg(
            Applicant_Count=("TARGET", "size"),
            Defaulters=("TARGET", "sum"),
            Default_Rate=("TARGET", "mean"),
        )
        grouped["Default_Rate"] *= 100
        table = pd.crosstab(temp["Score_Status"], temp["TARGET"])
        chi2, p, dof, expected = chi2_contingency(table, correction=False)
        missing_rate = grouped["Default_Rate"].get("Missing", np.nan)
        available_rate = grouped["Default_Rate"].get("Available", np.nan)
        rows.append({
            "Feature": feature,
            "Missing_Count": int(temp[feature].isna().sum()),
            "Missing_Percentage": float(temp[feature].isna().mean() * 100),
            "Missing_Default_Rate": float(missing_rate) if pd.notna(missing_rate) else np.nan,
            "Available_Default_Rate": float(available_rate) if pd.notna(available_rate) else np.nan,
            "Default_Rate_Difference": float(missing_rate - available_rate) if pd.notna(missing_rate) and pd.notna(available_rate) else np.nan,
            "Chi_Square": float(chi2),
            "P_Value": float(p),
            "Minimum_Expected_Count": float(expected.min()),
        })
    result = pd.DataFrame(rows)
    result["Adjusted_P_Value"] = fdr_adjust(result["P_Value"])
    result["Significant"] = result["Adjusted_P_Value"] < 0.05
    save_csv(result, report_dir / "external_score_missingness_analysis.csv")
    return result


# -----------------------------------------------------------------------------
# Visualizations
# -----------------------------------------------------------------------------

def make_plots(
    df: pd.DataFrame,
    correlation: pd.DataFrame,
    multivariate: Dict[str, pd.DataFrame],
    score_quartiles: pd.DataFrame,
    categorical_tables: Dict[str, pd.DataFrame],
    visual_dir: Path,
) -> None:
    # Target balance.
    counts = df["TARGET"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    target_labels = ["Repaid on time (0)", "Payment difficulties (1)"]
    bars = ax.bar(target_labels, counts.values)
    ax.set_title("Applicant Target Distribution")
    ax.set_ylabel("Applicants")
    ax.set_xlabel("")
    for patch, value in zip(bars, counts.values):
        ax.annotate(f"{value:,}", (patch.get_x() + patch.get_width()/2, patch.get_height()),
                    ha="center", va="bottom", fontsize=9)
    fig.tight_layout(); fig.savefig(visual_dir / "01_target_distribution.png", dpi=180); plt.close(fig)

    # Correlation matrix.
    fig, ax = plt.subplots(figsize=(13, 10))
    sns.heatmap(correlation, cmap="coolwarm", center=0, annot=True, fmt=".2f", linewidths=.3, ax=ax)
    ax.set_title("Numerical Feature Correlation Matrix")
    fig.tight_layout(); fig.savefig(visual_dir / "02_correlation_heatmap.png", dpi=180); plt.close(fig)

    # Income x credit burden heatmap.
    rate = multivariate["income_credit_rate"]
    fig, ax = plt.subplots(figsize=(11, 6))
    sns.heatmap(rate, annot=True, fmt=".2f", cmap="YlOrRd", linewidths=.4, ax=ax)
    ax.set_title("Default Rate (%) by Income and Credit Burden")
    ax.set_xlabel("Credit-to-income quartile")
    ax.set_ylabel("Income quartile")
    fig.tight_layout(); fig.savefig(visual_dir / "03_income_credit_burden_heatmap.png", dpi=180); plt.close(fig)

    # Age x occupation heatmap.
    rate = multivariate["age_occupation_rate"]
    fig, ax = plt.subplots(figsize=(13, 6))
    sns.heatmap(rate, annot=True, fmt=".1f", cmap="YlOrRd", linewidths=.3, ax=ax)
    ax.set_title("Default Rate (%) by Age Group and Occupation")
    ax.set_xlabel("Occupation (top 8 by frequency)")
    ax.set_ylabel("Age group")
    fig.tight_layout(); fig.savefig(visual_dir / "04_age_occupation_heatmap.png", dpi=180); plt.close(fig)

    # Housing x external score: mean score by target.
    housing = multivariate["housing_score_mean"]
    fig, ax = plt.subplots(figsize=(9, 5))
    housing.plot(kind="bar", ax=ax)
    ax.set_title("Average EXT_SOURCE_2 by Housing Type and Target")
    ax.set_ylabel("Mean EXT_SOURCE_2")
    ax.set_xlabel("Housing type")
    ax.legend(title="TARGET", labels=["Repaid (0)", "Payment difficulties (1)"])
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout(); fig.savefig(visual_dir / "05_housing_external_score.png", dpi=180); plt.close(fig)

    # External score quartile risk gradient.
    fig, ax = plt.subplots(figsize=(8.5, 5))
    for feature, group in score_quartiles.groupby("Feature"):
        ax.plot(group["Quartile"], group["Default_Rate"], marker="o", linewidth=2, label=feature)
    ax.set_title("Default Rate Across External Score Quartiles")
    ax.set_xlabel("Score quartile (lowest to highest)")
    ax.set_ylabel("Default rate (%)")
    ax.legend()
    fig.tight_layout(); fig.savefig(visual_dir / "06_external_score_quartiles.png", dpi=180); plt.close(fig)

    # Housing default-rate chart.
    if "NAME_HOUSING_TYPE" in categorical_tables:
        h = categorical_tables["NAME_HOUSING_TYPE"].sort_values("Default_Rate")
        fig, ax = plt.subplots(figsize=(8, 4.8))
        ax.barh(h["NAME_HOUSING_TYPE"], h["Default_Rate"])
        ax.set_title("Default Rate by Housing Type")
        ax.set_xlabel("Default rate (%)")
        fig.tight_layout(); fig.savefig(visual_dir / "07_housing_default_rate.png", dpi=180); plt.close(fig)

    # Occupation default rate.
    if "OCCUPATION_TYPE" in categorical_tables:
        o = categorical_tables["OCCUPATION_TYPE"].sort_values("Default_Rate", ascending=True)
        fig, ax = plt.subplots(figsize=(9, 7))
        ax.barh(o["OCCUPATION_TYPE"], o["Default_Rate"])
        ax.set_title("Default Rate by Occupation")
        ax.set_xlabel("Default rate (%)")
        fig.tight_layout(); fig.savefig(visual_dir / "08_occupation_default_rate.png", dpi=180); plt.close(fig)

    logging.info("Visualizations saved to %s", visual_dir)


# -----------------------------------------------------------------------------
# Main pipeline
# -----------------------------------------------------------------------------

def run_pipeline(data_dir: Path, output_dir: Path, chunk_size: int) -> None:
    setup_logging()
    paths = ensure_dirs(output_dir)
    report_dir = paths["reports"]
    processed_dir = paths["processed"]
    visual_dir = paths["visualizations"]

    logging.info("Starting Consumer Lending Risk analysis")
    logging.info("Data directory: %s", data_dir)
    logging.info("Output directory: %s", output_dir)

    applicants, applicant_header = load_applicants(data_dir)
    metadata, metadata_encoding = load_metadata(data_dir)
    app_audit = audit_applicants(applicants, applicant_header)

    applicant_ids = set(applicants["SK_ID_CURR"].dropna().tolist())
    previous_features, previous_audit = build_previous_loan_features(
        data_dir, applicant_ids, chunk_size
    )

    df = engineer_applicant_features(applicants, previous_features)
    if len(df) != len(applicants) or df["SK_ID_CURR"].nunique() != len(applicants):
        raise AssertionError("Applicant row count / unique ID validation failed after merge.")

    # Save feature base for reproducibility. It is an intermediate file and should
    # not be committed to a public GitHub repository.
    df.to_csv(processed_dir / "credit_risk_analysis_base.csv", index=False)
    previous_features.to_csv(processed_dir / "previous_loan_features.csv", index=False)
    logging.info("Analysis base saved: %s rows x %s columns", *df.shape)

    # Selected field missingness report.
    missing = df.isna().sum().rename("Missing_Count").to_frame()
    missing["Missing_Percentage"] = missing["Missing_Count"] / len(df) * 100
    save_csv(missing.sort_values("Missing_Percentage", ascending=False).reset_index(names="Feature"), report_dir / "selected_feature_missingness.csv")

    # Target distribution.
    target_distribution = df["TARGET"].value_counts(dropna=False).sort_index().rename_axis("TARGET").reset_index(name="Applicant_Count")
    target_distribution["Percentage"] = target_distribution["Applicant_Count"] / len(df) * 100
    save_csv(target_distribution, report_dir / "target_distribution.csv")

    # Metadata discrepancy check.
    metadata_audit = {}
    if metadata is not None and {"Table", "Row"}.issubset(metadata.columns):
        metadata_audit["metadata_shape"] = list(metadata.shape)
        metadata_audit["metadata_encoding"] = metadata_encoding
        prev_meta_raw = (
            metadata[metadata["Table"].astype(str).str.contains("previous", case=False, na=False)]["Row"]
            .dropna()
            .astype(str)
        )
        # Metadata labels can contain accidental leading/trailing spaces. Compare
        # normalized names so a label such as "SK_ID_PREV " is not falsely
        # reported as a missing source column when the CSV contains SK_ID_PREV.
        prev_meta_normalized = prev_meta_raw.str.strip()
        prev_actual_raw = list(pd.read_csv(data_dir / PREV_FILE, nrows=0).columns)
        prev_actual_normalized = {str(column).strip() for column in prev_actual_raw}
        missing_in_csv = sorted(set(prev_meta_normalized) - prev_actual_normalized)
        whitespace_labels = sorted({value for value in prev_meta_raw if value != value.strip()})
        metadata_audit["previous_metadata_fields_absent_from_csv"] = missing_in_csv
        metadata_audit["previous_metadata_labels_with_whitespace"] = whitespace_labels

    # EDA tables.
    save_csv(numerical_comparison(df), report_dir / "numerical_comparison_by_target.csv")
    categorical_tables = categorical_default_tables(df, report_dir)
    multivariate = multivariate_tables(df, report_dir)
    correlation, target_corr = correlation_tables(df, report_dir)
    outlier_summary, outlier_comparison = outlier_tables(df, report_dir)

    # Statistical hypothesis tests.
    mann_whitney = run_mann_whitney_tests(df)
    chi_square = run_chi_square_tests(df)
    global_summary = global_test_summary(mann_whitney, chi_square)
    previous_history_test = previous_history_chi_square(df)
    score_quartiles = external_score_quartiles(df, report_dir)
    score_missingness = external_score_missingness(df, report_dir)

    save_csv(mann_whitney, report_dir / "mann_whitney_results.csv")
    save_csv(chi_square, report_dir / "chi_square_results.csv")
    save_csv(global_summary, report_dir / "global_statistical_test_summary.csv")
    save_csv(previous_history_test, report_dir / "previous_history_chi_square_test.csv")

    make_plots(df, correlation, multivariate, score_quartiles, categorical_tables, visual_dir)

    # Final audit / execution summary.
    app_audit.update(previous_audit)
    app_audit.update({
        "analysis_base_rows": int(len(df)),
        "analysis_base_columns": int(df.shape[1]),
        "applicants_with_previous_history": int((df["PREV_APP_COUNT"] > 0).sum()),
        "applicants_without_previous_history": int((df["PREV_APP_COUNT"] == 0).sum()),
        "post_merge_duplicate_applicant_ids": int(df["SK_ID_CURR"].duplicated().sum()),
        "overall_default_rate_percent": float(df["TARGET"].mean() * 100),
        "mann_whitney_tests": int(len(mann_whitney)),
        "categorical_chi_square_tests": int(len(chi_square)),
        "globally_significant_tests": int(global_summary["Significant"].sum()),
        "globally_non_significant_tests": int((~global_summary["Significant"]).sum()),
        "metadata_audit": metadata_audit,
        "notes": [
            "Outliers are flagged using IQR; they are not automatically removed.",
            "Missing values are preserved for analysis-specific handling.",
            "Previous-loan rows outside the current applicant cohort are excluded from the applicant-level feature merge, but are counted in the audit.",
            "The script does not train or validate a predictive model.",
        ],
    })
    save_json(app_audit, report_dir / "run_summary.json")

    # Save concise run notes.
    notes = [
        "Consumer Lending Risk Analysis - Run Notes",
        "==========================================",
        f"Applicant rows: {len(df):,}",
        f"Applicant columns in source: {len(applicant_header):,}",
        f"Previous-loan rows: {previous_audit['previous_loan_rows']:,}",
        f"Matched previous-loan rows: {previous_audit['matched_previous_loan_rows']:,}",
        f"Unmatched previous-loan rows: {previous_audit['unmatched_previous_loan_rows']:,}",
        f"Applicants with previous history: {(df['PREV_APP_COUNT'] > 0).sum():,}",
        f"Applicants without previous history: {(df['PREV_APP_COUNT'] == 0).sum():,}",
        f"Overall payment-difficulty rate: {df['TARGET'].mean() * 100:.2f}%",
        f"Globally significant primary tests: {int(global_summary['Significant'].sum())}/{len(global_summary)}",
        "",
        "Interpretation caution: TARGET=1 represents payment difficulties as defined in the assignment;",
        "it should not be described as a legally confirmed default for every account.",
        "",
        "Project scope gaps to address or disclose:",
        "- An industry benchmark value/source was not supplied, so benchmark testing is not performed.",
        "- Housing analysis uses housing type and EXT_SOURCE_2; detailed housing-condition fields are not exhaustively modelled.",
        "- No predictive model, out-of-sample validation, ROC-AUC, calibration, or threshold evaluation is included.",
    ]
    (report_dir / "run_notes.txt").write_text("\n".join(notes), encoding="utf-8")

    logging.info("Pipeline completed successfully.")
    logging.info("Reports: %s", report_dir)
    logging.info("Processed files: %s", processed_dir)
    logging.info("Visualizations: %s", visual_dir)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Consumer lending credit-risk EDA and statistical tests")
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR, help="Folder containing the three input CSV files")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR, help="Folder for processed files, reports, and plots")
    parser.add_argument("--chunksize", type=int, default=DEFAULT_CHUNK_SIZE, help="Previous-loan CSV chunk size")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    try:
        run_pipeline(Path(args.data_dir).expanduser(), Path(args.output_dir).expanduser(), args.chunksize)
    except Exception as exc:
        logging.exception("Pipeline failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
