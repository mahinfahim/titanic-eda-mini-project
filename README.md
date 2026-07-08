# Titanic Survival — Data Analysis Mini Project

**PKCERT AI & Software Development Internship — Task 04, Part C**
**Author:** Mahin (Reg. No. 230201012, Batch CS 04B)

## 1. Dataset Description

The project uses the **Titanic passenger dataset**, a well-known public
dataset describing the passengers aboard the RMS Titanic and whether
they survived the sinking on 15 April 1912. It is loaded here via
`seaborn.load_dataset("titanic")` and saved locally as `titanic.csv`.

- **Rows:** 891 passengers
- **Columns:** 15

| Column | Description |
|---|---|
| survived | 0 = did not survive, 1 = survived (target variable) |
| pclass | Ticket class (1 = 1st, 2 = 2nd, 3 = 3rd) |
| sex | Passenger's sex |
| age | Age in years |
| sibsp | # of siblings/spouses aboard |
| parch | # of parents/children aboard |
| fare | Ticket fare |
| embarked / embark_town | Port of embarkation (C, Q, S) |
| class | Same as pclass, as text |
| who | man / woman / child |
| adult_male | Boolean flag |
| deck | Deck letter (mostly missing) |
| alive | Text version of `survived` |
| alone | Whether the passenger travelled alone |

## 2. Data Cleaning Process

Implemented in `analysis.py`:

1. **`deck` column** — dropped, since ~77% of its values were missing;
   imputing that much missing data would introduce more noise than signal.
2. **`age` column** — 177 missing values filled with the **median age**
   (median chosen over mean because age is right-skewed and the median
   is more robust to outliers).
3. **`embarked` / `embark_town`** — 2 missing values filled with the
   **mode** (most frequent port, "S" — Southampton).
4. **Duplicate rows** — checked, but intentionally **not removed**. This
   dataset has no passenger ID or name column, so rows that match on
   every remaining attribute are almost certainly distinct passengers
   who coincidentally share the same class/sex/age/fare rather than
   true duplicate records.

The cleaned dataset is saved as `titanic_cleaned.csv`.

## 3. Analysis Performed

- Summary statistics (`describe()`) for all numerical columns.
- Overall and grouped survival rates (by sex, by passenger class).
- Average fare per class and average age by survival status.
- Exploratory Data Analysis (EDA) visualizations:
  - `eda_overview.png` — survival counts, survival rate by sex, survival
    rate by class, and age distribution (4-panel figure).
  - `correlation_heatmap.png` — correlation matrix of numerical features
    (survived, pclass, age, sibsp, parch, fare).

## 4. Key Findings

1. Overall survival rate was **38.4%**.
2. **Sex was the strongest predictor of survival**: women survived at
   **74.2%** vs. men at **21.5%** ("women and children first").
3. **Passenger class mattered**: 1st class passengers survived at
   **63.3%**, 2nd class at **50.6%**, and 3rd class at only **25.9%**.
4. Average fare dropped sharply from 1st to 3rd class (**~$85 → ~$14**),
   reinforcing that wealthier, higher-class passengers had better access
   to lifeboats.
5. Age distribution was concentrated between 20–40 years old; missing
   ages were imputed with the median (28) to avoid distorting this shape.

## 5. How to Run

```bash
pip install pandas numpy matplotlib seaborn
python analysis.py
```

This will print the full analysis to the console and regenerate
`titanic_cleaned.csv`, `eda_overview.png`, and `correlation_heatmap.png`.

## 6. Files in This Project

```
mini_project/
├── analysis.py              # Main analysis script
├── titanic.csv               # Raw dataset
├── titanic_cleaned.csv       # Cleaned dataset (generated)
├── eda_overview.png          # EDA charts (generated)
├── correlation_heatmap.png   # Correlation heatmap (generated)
└── README.md                 # This file
```
