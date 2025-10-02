# heart_tree_models.py

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier, export_graphviz
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import graphviz
import os

# --------------------------
# 1. Load Dataset
# --------------------------
df = pd.read_csv("heart diesease prediction.csv")

# Encode categorical variables (ChestPainType, RestingECG, etc.)
df_encoded = pd.get_dummies(df, drop_first=True)

X = df_encoded.drop("HeartDisease", axis=1)
y = df_encoded["HeartDisease"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)


# --------------------------
# 2. Decision Tree Classifier
# --------------------------
dt = DecisionTreeClassifier(random_state=42)
dt.fit(X_train, y_train)

y_pred_dt = dt.predict(X_test)

print("📌 Decision Tree Accuracy:", accuracy_score(y_test, y_pred_dt))
print("\nClassification Report (Decision Tree):\n", classification_report(y_test, y_pred_dt))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_dt))

# Visualize Decision Tree
dot_data = export_graphviz(
    dt, out_file=None,
    feature_names=list(X.columns),
    class_names=[str(c) for c in np.unique(y)],
    filled=True, rounded=True, special_characters=True
)
graph = graphviz.Source(dot_data)


# Save decision tree visualization
try:
    graph.render("decision_tree", format="pdf", cleanup=True)
    print("Decision Tree saved as 'decision_tree.pdf'")
except Exception as e:
    print("⚠️ Could not render decision tree with Graphviz. Please install Graphviz system package.")
    print("Error details:", e)


# --------------------------
# 3. Overfitting Analysis (Control max_depth)
# --------------------------
train_acc, test_acc = [], []
depths = range(1, 15)

for d in depths:
    dt_depth = DecisionTreeClassifier(max_depth=d, random_state=42)
    dt_depth.fit(X_train, y_train)
    train_acc.append(dt_depth.score(X_train, y_train))
    test_acc.append(dt_depth.score(X_test, y_test))

plt.figure(figsize=(8,5))
plt.plot(depths, train_acc, label="Train Accuracy", marker="o")
plt.plot(depths, test_acc, label="Test Accuracy", marker="o")
plt.xlabel("Max Depth")
plt.ylabel("Accuracy")
plt.title("Overfitting Analysis - Decision Tree")
plt.legend()
plt.grid(True)
plt.savefig("overfitting_analysis.png")
plt.show()

# --------------------------
# 4. Random Forest Classifier
# --------------------------
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)

y_pred_rf = rf.predict(X_test)

print("\n📌 Random Forest Accuracy:", accuracy_score(y_test, y_pred_rf))
print("\nClassification Report (Random Forest):\n", classification_report(y_test, y_pred_rf))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_rf))

# --------------------------
# 5. Feature Importance
# --------------------------
importances = rf.feature_importances_
indices = np.argsort(importances)[::-1]

plt.figure(figsize=(10,6))
plt.bar(range(X.shape[1]), importances[indices], align="center")
plt.xticks(range(X.shape[1]), X.columns[indices], rotation=90)
plt.title("Feature Importances - Random Forest")
plt.tight_layout()
plt.savefig("feature_importances.png")
plt.show()

# --------------------------
# 6. Cross-Validation
# --------------------------
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

cv_scores_dt = cross_val_score(dt, X, y, cv=cv)
cv_scores_rf = cross_val_score(rf, X, y, cv=cv)

print("\n📌 Cross-Validation (Decision Tree):", cv_scores_dt)
print("Mean CV Accuracy (Decision Tree):", np.mean(cv_scores_dt))

print("\n📌 Cross-Validation (Random Forest):", cv_scores_rf)
print("Mean CV Accuracy (Random Forest):", np.mean(cv_scores_rf))
