# %%
# Author: Mahesh Tambe
# EmpCode: 3199058
# Email: mahesh.tambe@nagarro.com

# Problem Objective: Based on given information ML model should be able to predict if a person is likely to have heart attack or not.

  # 1. Load the data:
  # 2. Perform the exploratory data analysis

# %%
# Imports & Setup
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings("ignore")

# %%
# 1] Load the Data
df = pd.read_csv("../data/US_Heart_Patients.csv")
df.rename(columns={"Heart-Att": "HeartAttackRisk"}, inplace=True)

# %%
# 2] Perform the exploratory data analysis 
# First 10 Rows
df.head(10)

# %%
# 5-point summary
df.describe()

# %%
# Information about the column (data types)
df.info()

# %%
# Number of outliers(extra points)
def count_outliers(col):
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    return ((df[col] < lower) | (df[col] > upper)).sum()

num_cols = df.select_dtypes(include="number").columns
outlier_counts = {col: count_outliers(col) for col in num_cols}
pd.Series(outlier_counts).sort_values(ascending=False)

# %%
# Any missing value, if yes then counts for all the values column wise
df.isnull().sum()

# %%
# Correlation between variables, and their visual representation.
df["Gender"] = df["Gender"].map({"Male": 1, "Female": 0})
plt.figure(figsize=(12, 8))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Matrix")
plt.show()

# %%
# Distribution of the data
for col in num_cols:
    plt.figure(figsize=(6, 4))
    sns.histplot(df[col], kde=True, bins=30)
    plt.title(f"Distribution of {col}")
    plt.xlabel(col)
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.show()

# %%
# Draw the charts and graphs for the above points if required
# 1] Pie chart Gender Distribution

import matplotlib.pyplot as plt

# Count gender values
gender_counts = df['Gender'].value_counts()

# Optional: Map encoded values back to labels if needed
# If Gender is already encoded (Male=1, Female=0), use:
gender_labels = ['Male' if val == 1 else 'Female' for val in gender_counts.index]

# Plot pie chart
plt.figure(figsize=(6,6))
plt.pie(gender_counts, labels=gender_labels, autopct='%1.1f%%', startangle=90, colors=['skyblue', 'lightcoral'])
plt.title("Gender Distribution")
plt.axis('equal')  # Equal aspect ratio ensures pie is circular
plt.show()


# %%
# 2] Pie chart Age Group Distribution

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Step 1: Determine dynamic bin edges
min_age = int(df["age"].min())
max_age = int(df["age"].max())
bin_width = 10  # You can change this to 5 or any other interval

bins = np.arange(min_age, max_age + bin_width, bin_width)

# Step 2: Create age group labels dynamically
labels = [f"{b}-{b+bin_width-1}" for b in bins[:-1]]

# Step 3: Bin the age column
df["AgeGroup"] = pd.cut(df["age"], bins=bins, labels=labels, right=False)

# Step 4: Count and plot
age_counts = df["AgeGroup"].value_counts().sort_index()

plt.figure(figsize=(7,7))
plt.pie(age_counts, labels=age_counts.index, autopct='%1.1f%%', startangle=90, colors=sns.color_palette("pastel"))
plt.title("Age Group Distribution")
plt.axis('equal')
plt.show()
	

# %%
# Boxplots
for col in df.select_dtypes(include='number').columns:
    plt.figure(figsize=(6,4))
    sns.boxplot(x=df[col])
    plt.title(f"Boxplot of {col}")
    plt.show()



