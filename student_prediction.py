# ==================================================
# PROJECT 4: STUDENT MARKS AND PASS/FAIL PREDICTION
# ==================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    confusion_matrix,
    classification_report
)

# ==================================================
# PART 1: STUDENT MARKS PREDICTION
# SLIDE 1 AND SLIDE 2
# ==================================================

print("\n========== STUDENT MARKS PREDICTION ==========")

# 1. CREATE DATASET

data = {
    "study_hours": [1, 2, 3, 4, 5, 6, 7, 8],
    "marks": [32, 38, 45, 52, 60, 66, 74, 81]
}

df = pd.DataFrame(data)

# 2. INSPECT DATASET

print("\nFirst Five Rows:")
print(df.head())

print("\nDataset Information:")
print(df.info())

print("\nStatistical Description:")
print(df.describe())

# 3. CHECK MISSING VALUES

print("\nMissing Values:")
print(df.isnull().sum())

# 4. CHECK INVALID VALUES

invalid_rows = df[
    (df["study_hours"] < 0) |
    (df["marks"] < 0) |
    (df["marks"] > 100)
]

print("\nInvalid Rows:")
print(invalid_rows)

# Remove missing or invalid rows if present
df = df.dropna()

df = df[
    (df["study_hours"] >= 0) &
    (df["marks"] >= 0) &
    (df["marks"] <= 100)
]

# 5. SELECT FEATURES AND TARGET

X = df[["study_hours"]]
y = df["marks"]

print("\nInput (X):")
print(X)

print("\nTarget (y):")
print(y)

# 6. SPLIT DATASET

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

# 7. TRAIN LINEAR REGRESSION MODEL

model = LinearRegression()
model.fit(X_train, y_train)

# 8. PREDICT TEST VALUES

y_pred = model.predict(X_test)

print("\nActual Marks:")
print(y_test.values)

print("\nPredicted Marks:")
print(y_pred)

# 9. EVALUATE MODEL

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation:")
print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)
print("R2 Score:", r2)

# 10. PREDICT MARKS FOR A NEW STUDENT

new_student = pd.DataFrame({
    "study_hours": [5.5]
})

new_prediction = model.predict(new_student)

print("\nNew Student Study Hours:", 5.5)
print("Predicted Exam Marks:", new_prediction[0])


# ==================================================
# PART 2: VISUALIZE ACTUAL VALUES AND PREDICTIONS
# SLIDE 3
# ==================================================

print("\n========== DATA VISUALIZATION ==========")

plt.scatter(
    X["study_hours"],
    y,
    label="Actual observations"
)

# Sort values before drawing regression line
X_sorted = X.sort_values("study_hours")

plt.plot(
    X_sorted,
    model.predict(X_sorted),
    label="Regression line"
)

plt.xlabel("Study Hours")
plt.ylabel("Exam Marks")
plt.title("Student Marks Prediction")
plt.legend()
plt.grid(True)

# SAVE CHART IN OUTPUTS/CHARTS
output_dir = Path(__file__).resolve().parent.parent / "outputs" / "charts"
output_dir.mkdir(parents=True, exist_ok=True)

plt.savefig(output_dir / "student_marks_prediction.png")

# DISPLAY CHART
plt.show()


# ==================================================
# PART 3: PASS/FAIL PREDICTION
# SLIDE 4
# ==================================================

print("\n========== PASS/FAIL PREDICTION ==========")

# 1. CREATE LABELLED DATASET

pass_data = {
    "study_hours": [
        1, 2, 2, 3, 3, 4, 4, 2,
        5, 5, 6, 6, 7, 7, 8, 8,
        4, 5, 6, 3, 7, 2, 8, 5
    ],

    "attendance": [
        40, 45, 50, 55, 60, 50, 65, 48,
        75, 80, 85, 78, 90, 88, 95, 92,
        70, 75, 80, 45, 85, 55, 98, 82
    ],

    "previous_marks": [
        25, 30, 35, 40, 42, 38, 45, 32,
        55, 60, 65, 58, 70, 72, 85, 80,
        50, 58, 68, 35, 75, 40, 90, 62
    ],

    "passed": [
        0, 0, 0, 0, 0, 0, 0, 0,
        1, 1, 1, 1, 1, 1, 1, 1,
        1, 1, 1, 0, 1, 0, 1, 1
    ]
}

df2 = pd.DataFrame(pass_data)

print("\nPass/Fail Dataset:")
print(df2)

# 2. CHECK MISSING VALUES

print("\nMissing Values:")
print(df2.isnull().sum())

# 3. SELECT FEATURES AND TARGET

X2 = df2[
    ["study_hours", "attendance", "previous_marks"]
]

y2 = df2["passed"]

# 4. SPLIT DATASET

X_train2, X_test2, y_train2, y_test2 = train_test_split(
    X2,
    y2,
    test_size=0.25,
    random_state=42,
    stratify=y2
)

# 5. TRAIN LOGISTIC REGRESSION MODEL
# Scaling helps features with different ranges.

model2 = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=1000)
)

model2.fit(X_train2, y_train2)

# 6. PREDICT CLASS

y_pred2 = model2.predict(X_test2)

print("\nActual Pass/Fail:")
print(y_test2.values)

print("\nPredicted Pass/Fail:")
print(y_pred2)

# 7. EVALUATE MODEL

accuracy = accuracy_score(y_test2, y_pred2)

print("\nAccuracy:", accuracy)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test2, y_pred2))

print("\nClassification Report:")
print(classification_report(y_test2, y_pred2, zero_division=0))

# 8. PREDICT FOR A NEW STUDENT

new_student2 = pd.DataFrame({
    "study_hours": [5],
    "attendance": [80],
    "previous_marks": [65]
})

prediction = model2.predict(new_student2)

probability = model2.predict_proba(new_student2)

print("\nNew Student Details:")
print(new_student2)

if prediction[0] == 1:
    print("Predicted Result: PASS")
else:
    print("Predicted Result: FAIL")

print("\nFail Probability:", probability[0][0])
print("Pass Probability:", probability[0][1])


# ==================================================
# PART 4: UNDERSTANDING CLASSIFICATION MISTAKES
# ==================================================

print("\n========== CLASSIFICATION MISTAKES ==========")

print("False Positive: Predicted PASS but actually FAIL.")
print("False Negative: Predicted FAIL but actually PASS.")

print("Both mistakes matter because they give incorrect results.")

# ==================================================
# PROJECT COMPLETED
# ==================================================

print("\n========== PROJECT COMPLETED ==========")
