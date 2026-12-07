# Consumer Lending Risk Insights Through Data-Driven Analytics

This hand-off contains the consolidated analysis script and the final EDA/statistical testing report for the CDAC credit-risk case study.

## Files

- `Consumer_Lending_Risk_Analysis.py` - complete reusable Python pipeline.
- `Consumer_Lending_Risk_Insights_Report.pdf` - consolidated report incorporating the validated full-data Colab execution.
- `requirements.txt` - Python package dependencies.
- `.gitignore` - keeps raw and large processed files out of Git.

## Source files expected

Place these three files together in a folder:

1. `credit_risk_applicants.csv`
2. `credit_risk_previous_loans.csv`
3. `credit_risk_metadata.csv`

The default data folder used by the script is `/content/drive/MyDrive/Resources` (Google Colab). The default output folder is `/content/drive/MyDrive/Consumer_Lending_Risk_Project`.

## Run in Google Colab

```python
from google.colab import drive
drive.mount('/content/drive')
```

Install dependencies:

```python
!pip install -r /content/drive/MyDrive/Consumer_Lending_Risk_Project/requirements.txt
```

Run the script:

```python
!python /content/drive/MyDrive/Consumer_Lending_Risk_Project/Consumer_Lending_Risk_Analysis.py \
  --data-dir /content/drive/MyDrive/Resources \
  --output-dir /content/drive/MyDrive/Consumer_Lending_Risk_Project \
  --chunksize 100000
```

Change the two paths if your Drive folders differ. If you run locally, pass local paths to `--data-dir` and `--output-dir`.

## Output folders

The script creates:

- `processed/credit_risk_analysis_base.csv` - one row per current applicant, including engineered and previous-loan aggregate features (47 columns with the supplied schema).
- `processed/previous_loan_features.csv` - prior-loan aggregates by `SK_ID_CURR`.
- `reports/` - CSV tables for target distribution, missingness, target-wise numerical summaries, category default rates, multivariate pivots and counts, correlation, outliers, Mann-Whitney tests, Chi-square tests, global FDR correction, previous-history test, score quartiles, missing-score tests and run summary.
- `visualizations/` - target distribution, correlation heatmap, multivariate heatmaps and default-rate charts.

## Important interpretation notes

- `TARGET=1` means payment difficulties according to the assignment definition. It is treated as a payment-difficulty/default proxy, not automatically as a legally confirmed default or charge-off.
- Outliers are flagged using the IQR rule. They are not removed automatically.
- Missing values are retained for analysis-specific handling; blanket zero imputation is not performed.
- Prior-loan records outside the current applicant cohort are counted in the audit but excluded from the current-applicant feature merge. The merge is a left join so no current applicant is lost.
- The global primary hypothesis-test summary covers 14 numerical Mann-Whitney tests and 7 categorical Chi-square tests. A supplementary Chi-square test of the three prior-history groups is saved separately.
- This is an EDA and statistical-association workflow. It does not train a predictive model or report ROC-AUC, PR-AUC, calibration, expected loss or an approval threshold.
- The project brief requests an industry benchmark comparison, but no benchmark value/source was supplied. That test is therefore not included. The housing interaction currently uses housing type and `EXT_SOURCE_2`; it does not exhaustively analyse every detailed housing-condition variable.

## Reproducibility note

The full pipeline was subsequently executed successfully in Google Colab against the original source CSVs. The run processed 307,511 applicants and 1,670,214 previous-loan records, produced a 307,511 x 47 applicant-level analysis base, and generated 31 CSV report outputs plus visualizations. The shared validation output confirmed 307,511 unique applicant IDs, zero duplicate IDs after the merge, zero missing TARGET values, and 19 of 21 primary tests significant after global Benjamini-Hochberg correction.

The metadata audit found that `NFLAG_MICRO_CASH` is defined in the dictionary but absent from the actual previous-loan CSV. The metadata label `SK_ID_PREV ` has trailing whitespace and corresponds to the CSV field `SK_ID_PREV`; the script now trims metadata labels before comparing schemas.

The report includes a run-validation appendix. Run the script against the original Drive files to regenerate the tables and figures if the source data or code changes.

## Suggested GitHub handling

Commit the script, report, README, requirements file, and any approved small visual/report artifacts. Do **not** commit the original applicant/previous-loan CSVs or the generated full analysis-base CSV. Use an access-controlled Drive folder for data files where your course submission requires them.
