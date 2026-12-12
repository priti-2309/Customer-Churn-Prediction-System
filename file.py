import pandas as pd

# # Load original dataset
# df = pd.read_csv("Telco-Customer-Churn.csv")

# # Convert TotalCharges to numeric
# df["TotalCharges"] = pd.to_numeric(
#     df["TotalCharges"],
#     errors="coerce"
# )

# # Remove rows where TotalCharges could not be converted
# df = df.dropna(subset=["TotalCharges"])

# # Save cleaned dataset
# df.to_csv("Telco-Customer-Churn_Cleaned.csv", index=False)

# print("Cleaned CSV saved successfully!")
# print("Rows:", len(df))
# print("Columns:", len(df.columns))
# print("TotalCharges type:", df["TotalCharges"].dtype)

# Load cleaned dataset
df = pd.read_csv("Telco-Customer-Churn_Cleaned.csv")

# Remove customer ID
df = df.drop("customerID", axis=1)

# Encode target
df["Churn"] = df["Churn"].map({
    "No": 0,
    "Yes": 1
})

# Categorical columns
categorical_columns = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod"
]

# One-hot encoding
df = pd.get_dummies(
    df,
    columns=categorical_columns,
    drop_first=True,
    dtype=int
)

# Update the SAME cleaned CSV
df.to_csv("Telco-Customer-Churn_Cleaned.csv", index=False)

print("Cleaned CSV updated successfully!")
print("Final shape:", df.shape)
print(df.head())