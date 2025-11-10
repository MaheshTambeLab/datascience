# %%
# Author: Mahesh Tambe
# EmpCode: 3199058
# Email: mahesh.tambe@nagarro.com

# Problem Objective: Based on given information ML model should be able to predict if a person is likely to have heart attack or not.


  # 3. Data Preprocessing(BONUS POINTS):
  # 4. Split the dataset:
  # 5. Model preparation and evaluation
  # 6.Model Artifacts


# %%
# Imports & Setup
import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import f1_score, confusion_matrix, classification_report
import pickle, os, warnings
warnings.filterwarnings("ignore")

RANDOM_SEED = 13

# %%
# Load & Preprocess Data

df = pd.read_csv("../data/US_Heart_Patients.csv")
df.rename(columns={"Heart-Att": "HeartAttackRisk"}, inplace=True)

# %%
# Data Preprocessing(BONUS POINTS):
# Impute the missing values (if any).
# Outlier treatment (if any).
# Encode categorical features if needed.
# • Feature engineering(if applicable)

# Impute missing values
num_cols = df.select_dtypes(include="number").columns
df[num_cols] = SimpleImputer(strategy="median").fit_transform(df[num_cols])

# Encode Gender
df["Gender"] = LabelEncoder().fit_transform(df["Gender"])  # Male=1, Female=0

# %%
# • Outlier treatment (if any).
# Count Outliers Before
def count_outliers(col):
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    return ((df[col] < lower) | (df[col] > upper)).sum()

num_cols = df.select_dtypes(include="number").columns
outlier_counts = {col: count_outliers(col) for col in num_cols}
print("Outliers per column Before:")
print(outlier_counts)

# %%
# Clip Outliers
features_only = df.drop("HeartAttackRisk", axis=1)
target = df["HeartAttackRisk"]

# Clip only features
for col in features_only.select_dtypes(include="number").columns:
    Q1 = features_only[col].quantile(0.25)
    Q3 = features_only[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    features_only[col] = features_only[col].clip(lower, upper)

# Recombine
df = pd.concat([features_only, target], axis=1)

# %%
# Count Outliers After
def count_outliers(col):
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    return ((df[col] < lower) | (df[col] > upper)).sum()

num_cols = df.select_dtypes(include="number").columns
outlier_counts = {col: count_outliers(col) for col in num_cols}
print("Outliers per column After:")
print(outlier_counts)

# %%
print(df["HeartAttackRisk"].value_counts())

# %%
# Step 4: Split dataset (70/30)
X = df.drop("HeartAttackRisk", axis=1)
y = df["HeartAttackRisk"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, stratify=y, random_state=RANDOM_SEED)

# %%
# Step 5: Model preparation and evaluation

model = DecisionTreeClassifier(random_state=RANDOM_SEED, class_weight='balanced')
model.fit(X_train, y_train)

y_train_pred = model.predict(X_train)
y_test_pred = model.predict(X_test)

print("Train F1 Score:", f1_score(y_train, y_train_pred))
print("Test F1 Score:", f1_score(y_test, y_test_pred))

# %%
# Hyperparameter Tuning
params = {
    'max_depth': [3, 5, 7, 10],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4]
}

grid = GridSearchCV(DecisionTreeClassifier(random_state=RANDOM_SEED, class_weight='balanced'),
                    params, cv=5, scoring='f1')
grid.fit(X_train, y_train)
best_model = grid.best_estimator_

y_test_best = best_model.predict(X_test)

# %%
#  Confusion Matrix
print("Confusion Matrix:\n", confusion_matrix(y_test, y_test_best))

# %%
# Classification Report
print("Classification Report:\n", classification_report(y_test, y_test_best, zero_division=0))

# %%
# Model summary and performance
print("Model Summary:")
print(f"- Total samples: {len(df)}")
print(f"- Positive cases: {int(df['HeartAttackRisk'].sum())}")
print(f"- Train F1 Score: {f1_score(y_train, best_model.predict(X_train)):.2f}")
print(f"- Test F1 Score: {f1_score(y_test, y_test_best):.2f}")

# %%
# Model Artifacts
os.makedirs("../model", exist_ok=True)
with open("../model/heart_attack_model.pkl", "wb") as f:
    pickle.dump(best_model, f)
with open("../model/feature_order.pkl", "wb") as f:
    pickle.dump(X.columns.tolist(), f)

# %%
import pickle
feature_order = pickle.load(open("../model/feature_order.pkl", "rb"))
print("Expected features:", len(feature_order))
print("Feature names:", feature_order)


