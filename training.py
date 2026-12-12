
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# 1. Load dataset
file_path = r"F:\Customer Churn Prediction System\Telco-Customer-Churn_Cleaned.csv"

df = pd.read_csv(file_path)

# 2. Separate features and target
X = df.drop("Churn", axis=1)
y = df["Churn"]

# Remove customerID if present
if "customerID" in X.columns:
    X.drop("customerID", axis=1, inplace=True)

# 3. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 4. Train Random Forest
rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf_model.fit(X_train, y_train)

# 5. Predictions
y_pred = rf_model.predict(X_test)

# 6. Evaluation
print("Random Forest Accuracy:",
      round(accuracy_score(y_test, y_pred) * 100, 2), "%")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["Not Churned", "Churned"]
))

""" # Save model
with open("random_forest_model.pkl", "wb") as file:
    pickle.dump(rf_model, file)

print("\nRandom Forest model saved successfully!")


import pickle

# Save Random Forest model
with open("random_forest_model.pkl", "wb") as file:
    pickle.dump(rf_model, file)

print("\nRandom Forest model saved successfully!")  """