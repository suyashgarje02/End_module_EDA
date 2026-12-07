# Consumer Lending Risk Insights Through Data-Driven Analytics

## Project Overview

An exploratory data analysis and statistical hypothesis testing project focused on identifying factors associated with consumer loan repayment difficulties.

The project uses applicant information and previous loan application history to understand differences between applicants who experienced payment difficulties and those who repaid on time.

## Key Objectives

- Understand applicant demographics and financial characteristics.
- Analyse previous loan application behaviour.
- Identify patterns associated with loan repayment difficulties.
- Perform statistical hypothesis testing.
- Develop data-driven credit-risk recommendations.

## Dataset

The analysis uses three source files:

- `credit_risk_applicants.csv`
- `credit_risk_previous_loans.csv`
- `credit_risk_metadata.csv`

The original datasets are not included in this public repository.

## Methodology

1. Data quality assessment and cleaning
2. Feature engineering and previous-loan aggregation
3. Univariate, bivariate and multivariate EDA
4. Correlation and outlier analysis
5. Mann–Whitney U hypothesis testing
6. Chi-square tests and Cramér's V
7. Multiple-testing correction using Benjamini–Hochberg
8. Business recommendations and limitations

## Key Findings

- External credit scores showed the strongest numerical associations with payment difficulties.
- Default rates declined consistently across increasing external-score quartiles.
- Previous loan refusals were associated with higher current default incidence.
- Occupation and education showed statistically significant categorical associations.
- Missing external scores were associated with different default rates for two of the three external-score variables.

## Project Files

The complete project files are available in:

`Consumer_Lending_Risk_Submission_Package/`

This folder contains:

- Python analysis script
- Consolidated project report (PDF)
- Detailed project documentation
- Python dependencies

## Execution

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Run the analysis:

```bash
python Consumer_Lending_Risk_Analysis.py \
  --data-dir /path/to/Resources \
  --output-dir ./Consumer_Lending_Risk_Project
```

Refer to the detailed README inside the project folder for execution instructions.

## Important Note

This project focuses on exploratory analysis and statistical associations. It does not claim to provide a validated predictive credit-scoring model.

---

**Author:** Suyash Garje  
**Repository:** End_module_EDA
