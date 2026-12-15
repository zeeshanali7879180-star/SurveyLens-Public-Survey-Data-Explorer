
# ==========================================================
# SKILLME INTERNSHIP - WEEK 3
# SURVEYLENS: GROUPED STATISTICS AND MACHINE LEARNING
# ==========================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

from scipy.stats import ttest_ind

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# Load Week 2 cleaned dataset
df = pd.read_csv(r'C:\Users\HP\Downloads\survey_clean.csv')

print("Dataset loaded successfully!")
print("Dataset Shape:", df.shape)
print(df.head())

print("\nMissing Values:")
print(df.isnull().sum().sum())

# Group data by income
grouped_stats = df.groupby('income')[
    ['age', 'education_num', 'hours_per_week']
].agg(['mean', 'median', 'count'])

print("GROUPED STATISTICAL COMPARISON")
print(grouped_stats)

# Average working hours by income
hours_comparison = df.groupby('income')[
    'hours_per_week'
].mean()

print("\nAverage Working Hours:")
print(hours_comparison)

# Average age by income
age_comparison = df.groupby('income')['age'].mean()

print("\nAverage Age:")
print(age_comparison)

lower_income = df.loc[
    df['income'] == '<=50k',
    'hours_per_week'
]

higher_income = df.loc[
    df['income'] == '>50k',
    'hours_per_week'
]

# Welch's t-test
t_stat, p_value = ttest_ind(
    lower_income,
    higher_income,
    equal_var=False
)

mean_difference = (
    higher_income.mean() - lower_income.mean()
)

print("STATISTICAL SIGNIFICANCE TEST")
print("--------------------------------")
print("Lower Income Mean:", lower_income.mean())
print("Higher Income Mean:", higher_income.mean())
print("Mean Difference:", mean_difference)
print("T-statistic:", t_stat)
print("P-value:", p_value)

if p_value < 0.05:
    print("\nResult: Statistically significant difference.")
else:
    print("\nResult: No statistically significant difference.")

# Select features
features = [
    'age',
    'education_num',
    'hours_per_week',
    'capital_gain',
    'capital_loss'
]

X = df[features]
y = df['income']

print("Features:")
print(X.head())

print("\nTarget Distribution:")
print(y.value_counts())

print("\nFeature Shape:", X.shape)
print("Target Shape:", y.shape)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training Features:", X_train.shape)
print("Testing Features:", X_test.shape)

print("Training Target:", y_train.shape)
print("Testing Target:", y_test.shape)

# Create machine learning pipeline
model = Pipeline([
    ('scaler', StandardScaler()),
    ('classifier', LogisticRegression(max_iter=1000))
])

# Train model
model.fit(X_train, y_train)
# Save trained model
os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/surveylens_model.pkl")

print("Model saved successfully!")

print("Logistic Regression Model Trained Successfully!")

# Predictions
y_pred = model.predict(X_test)

print("\nPredictions:")
print(y_pred[:15])

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("MODEL ACCURACY")
print("----------------")
print(f"Accuracy: {accuracy:.4f}")
print(f"Accuracy Percentage: {accuracy * 100:.2f}%")

# Classification report
print("\nCLASSIFICATION REPORT")
print("----------------------")

report = classification_report(
    y_test,
    y_pred,
    zero_division=0
)

print(report)

# Generate confusion matrix
cm = confusion_matrix(
    y_test,
    y_pred,
    labels=['<=50k', '>50k']
)

print("CONFUSION MATRIX")
print(cm)

# Visualize confusion matrix
plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=['<=50K', '>50K'],
    yticklabels=['<=50K', '>50K']
)

plt.title('Logistic Regression - Confusion Matrix')
plt.xlabel('Predicted Income')
plt.ylabel('Actual Income')

plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=300, bbox_inches="tight")
plt.show()

# Get detailed classification metrics
report_dict = classification_report(
    y_test,
    y_pred,
    output_dict=True,
    zero_division=0
)

classes = ['<=50k', '>50k']

for category in classes:
    print(f"\nCategory: {category}")
    print("Precision:", round(report_dict[category]['precision'], 3))
    print("Recall:", round(report_dict[category]['recall'], 3))
    print("F1-score:", round(report_dict[category]['f1-score'], 3))

# Find category with lowest recall
lowest_recall_category = min(
    classes,
    key=lambda category: report_dict[category]['recall']
)

print("\nModel struggles most with:", lowest_recall_category)
print(
    "Its recall is:",
    round(report_dict[lowest_recall_category]['recall'], 3)
)

correct_predictions = np.trace(cm)
total_predictions = cm.sum()

print("\nMODEL INTERPRETATION")
print("--------------------")

print(
    f"The Logistic Regression model achieved "
    f"{accuracy * 100:.2f}% accuracy on the test dataset."
)

print(
    f"It correctly classified {correct_predictions} "
    f"out of {total_predictions} test records."
)

print(
    f"The model struggles most with the "
    f"{lowest_recall_category} income category, "
    f"which has a recall of "
    f"{report_dict[lowest_recall_category]['recall']:.3f}."
)

print(
    "The confusion matrix shows where the model "
    "correctly predicts income and where it makes mistakes."
)

plt.figure(figsize=(8, 5))

sns.barplot(
    data=df,
    x='income',
    y='hours_per_week',
    hue='income',
    palette='viridis',
    errorbar=None,
    legend=False
)

plt.title('Average Working Hours by Income Group')
plt.xlabel('Income Category')
plt.ylabel('Average Working Hours')

plt.tight_layout()
plt.show()
