"""
PKCERT AI & Software Development Internship
Task 04 - Part C: Data Analysis Mini Project
Dataset : Titanic Passenger Dataset (titanic.csv)
Author  : Mahin (Reg. No. 230201012, Batch CS 04B)

This script:
  1. Loads the Titanic dataset
  2. Cleans missing values
  3. Generates summary statistics
  4. Performs exploratory data analysis (EDA)
  5. Saves charts used in the README / report
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")
pd.set_option("display.width", 120)

# -------------------------------------------------------------------
# 1. Load dataset
# -------------------------------------------------------------------
print("="*70)
print("PART C - DATA ANALYSIS MINI PROJECT (Titanic Dataset)")
print("="*70)

df = pd.read_csv("titanic.csv")
print("\n--- 1. Dataset Loaded ---")
print("Shape (rows, columns):", df.shape)
print("\nColumn names:\n", df.columns.tolist())
print("\nFirst 5 rows:\n", df.head())
print("\nData types:\n", df.dtypes)

# -------------------------------------------------------------------
# 2. Explore missing values
# -------------------------------------------------------------------
print("\n--- 2. Missing Values (before cleaning) ---")
missing_before = df.isnull().sum()
print(missing_before[missing_before > 0])

# -------------------------------------------------------------------
# 3. Data cleaning
# -------------------------------------------------------------------
print("\n--- 3. Data Cleaning ---")

df_clean = df.copy()

# 'deck' has too many missing values (~77%) -> drop the column
if "deck" in df_clean.columns:
    missing_pct = df_clean["deck"].isnull().mean() * 100
    print(f"'deck' column is {missing_pct:.1f}% missing -> dropping column")
    df_clean = df_clean.drop(columns=["deck"])

# 'age' -> fill missing values with the median age
median_age = df_clean["age"].median()
df_clean["age"] = df_clean["age"].fillna(median_age)
print(f"'age' missing values filled with median age = {median_age}")

# 'embarked' / 'embark_town' -> fill missing values with the mode
mode_embarked = df_clean["embarked"].mode()[0]
df_clean["embarked"] = df_clean["embarked"].fillna(mode_embarked)
mode_town = df_clean["embark_town"].mode()[0]
df_clean["embark_town"] = df_clean["embark_town"].fillna(mode_town)
print(f"'embarked' missing values filled with mode = '{mode_embarked}'")

# Check for fully duplicated rows. NOTE: this dataset has no unique
# passenger ID/name column, so rows that match on every remaining field
# are most likely distinct real passengers who share the same class,
# sex, age, fare, etc. by coincidence -- not genuine duplicate records.
# We therefore report them but deliberately do NOT drop them.
duplicates = df_clean.duplicated().sum()
print(f"Fully duplicated rows found: {duplicates} "
      "(kept -- dataset has no passenger ID, so these are almost "
      "certainly distinct passengers with matching attributes, not "
      "true duplicate entries)")

print("\n--- Missing Values (after cleaning) ---")
missing_after = df_clean.isnull().sum()
print(missing_after[missing_after > 0] if missing_after.sum() > 0
      else "No missing values remain.")

df_clean.to_csv("titanic_cleaned.csv", index=False)
print("\nCleaned dataset saved as 'titanic_cleaned.csv'")

# -------------------------------------------------------------------
# 4. Summary statistics
# -------------------------------------------------------------------
print("\n--- 4. Summary Statistics ---")
print("\nNumerical summary (describe):\n", df_clean.describe())

print("\nOverall survival rate: {:.2f}%".format(
    df_clean["survived"].mean() * 100))

print("\nSurvival rate by sex:\n",
      df_clean.groupby("sex")["survived"].mean() * 100)

print("\nSurvival rate by passenger class:\n",
      df_clean.groupby("pclass")["survived"].mean() * 100)

print("\nAverage fare by passenger class:\n",
      df_clean.groupby("pclass")["fare"].mean())

print("\nAverage age by survival status:\n",
      df_clean.groupby("survived")["age"].mean())

# -------------------------------------------------------------------
# 5. Exploratory Data Analysis (EDA) + charts
# -------------------------------------------------------------------
print("\n--- 5. Exploratory Data Analysis ---")

fig, axes = plt.subplots(2, 2, figsize=(12, 9))

# Survival count
sns.countplot(data=df_clean, x="survived", ax=axes[0, 0], hue="survived",
              palette="Set2", legend=False)
axes[0, 0].set_title("Survival Count (0 = Did not survive, 1 = Survived)")
axes[0, 0].set_xlabel("Survived")

# Survival rate by sex
sns.barplot(data=df_clean, x="sex", y="survived", ax=axes[0, 1],
            hue="sex", palette="Set2", legend=False)
axes[0, 1].set_title("Survival Rate by Sex")
axes[0, 1].set_ylabel("Survival Rate")

# Survival rate by class
sns.barplot(data=df_clean, x="pclass", y="survived", ax=axes[1, 0],
            hue="pclass", palette="Set2", legend=False)
axes[1, 0].set_title("Survival Rate by Passenger Class")
axes[1, 0].set_ylabel("Survival Rate")

# Age distribution
sns.histplot(df_clean["age"], bins=30, kde=True, ax=axes[1, 1], color="teal")
axes[1, 1].set_title("Age Distribution of Passengers")

plt.tight_layout()
plt.savefig("eda_overview.png", dpi=150)
print("Saved chart: eda_overview.png")

plt.figure(figsize=(6, 5))
corr = df_clean[["survived", "pclass", "age", "sibsp", "parch", "fare"]].corr()
sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Heatmap of Numerical Features")
plt.tight_layout()
plt.savefig("correlation_heatmap.png", dpi=150)
print("Saved chart: correlation_heatmap.png")

# -------------------------------------------------------------------
# 6. Key findings
# -------------------------------------------------------------------
print("\n--- 6. Key Findings ---")
findings = f"""
1. Overall survival rate was {df_clean['survived'].mean()*100:.1f}%.
2. Female passengers survived at a much higher rate
   ({df_clean.groupby('sex')['survived'].mean()['female']*100:.1f}%) than
   male passengers ({df_clean.groupby('sex')['survived'].mean()['male']*100:.1f}%).
3. First-class passengers had the highest survival rate
   ({df_clean.groupby('pclass')['survived'].mean()[1]*100:.1f}%), while
   third-class passengers had the lowest
   ({df_clean.groupby('pclass')['survived'].mean()[3]*100:.1f}%).
4. Fare was positively correlated with survival, consistent with
   wealthier passengers occupying higher classes and being closer to
   lifeboats.
5. Most passengers were between 20-40 years old, and the median age
   ({median_age}) was used to fill missing age values without skewing
   the distribution.
"""
print(findings)

print("="*70)
print("END OF PART C")
print("="*70)
