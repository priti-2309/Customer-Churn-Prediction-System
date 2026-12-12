import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("Telco-Customer-Churn_Cleaned.csv")

# print("Dataset Shape:")
# print(df.shape)

# print("\nFirst 5 Rows:")
# print(df.head())

# print("\nColumn Names:")
# print(df.columns.tolist())

# print("\nData Types:")
# print(df.dtypes)

# print("\nMissing Values:")
# print(df.isnull().sum())

# print("\nDuplicate Rows:")
# print(df.duplicated().sum())

# print("\nChurn Distribution:")
# print(df["Churn"].value_counts())

#Conversion of Total Charges from string to numerical value and deleting missing values after conversion
# print("BEFORE CLEANING:")
# print(df["TotalCharges"].dtype)
# print(df["TotalCharges"].isnull().sum())

# # Convert TotalCharges to numeric
# df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

# # Remove rows where TotalCharges is missing
# df = df.dropna(subset=["TotalCharges"])

# print("\nAFTER CLEANING:")
# print(df["TotalCharges"].dtype)
# print(df["TotalCharges"].isnull().sum())
# print(df.shape)

# #Churn Distibution
# print("\nChurn Distribution:")
# print(df["Churn"].value_counts())

# print("\nChurn Percentage:")
# print(df["Churn"].value_counts(normalize=True) * 100)

# df["Churn"].value_counts().plot(kind="bar")

# plt.title("Customer Churn Distribution")
# plt.xlabel("Churn")
# plt.ylabel("Number of Customers")
# plt.xticks(rotation=0)
# plt.show()


# CATEGORICAL FEATURES vs CHURN

# categorical_columns = [
#     "gender",
#     "SeniorCitizen",
#     "Partner",
#     "Dependents",
#     "PhoneService",
#     "MultipleLines",
#     "InternetService",
#     "OnlineSecurity",
#     "OnlineBackup",
#     "DeviceProtection",
#     "TechSupport",
#     "StreamingTV",
#     "StreamingMovies",
#     "Contract",
#     "PaperlessBilling",
#     "PaymentMethod"
# ]

# for column in categorical_columns:

#     print("\n" + "=" * 50)
#     print(column, "vs Churn")
#     print("=" * 50)

#     result = pd.crosstab(
#         df[column],
#         df["Churn"],
#         normalize="index"
#     ) * 100

#     print(result.round(2))

#     result.plot(kind="bar")

#     plt.title(f"{column} vs Churn")
#     plt.xlabel(column)
#     plt.ylabel("Churn Percentage")
#     plt.xticks(rotation=45)
#     plt.tight_layout()
#     plt.show()

#NUMERICAL FEATURES VS CHURN
# numerical_columns = [
#     "tenure",
#     "MonthlyCharges",
#     "TotalCharges"
# ]

# for column in numerical_columns:

#     print("\n" + "=" * 50)
#     print(column, "vs Churn")
#     print("=" * 50)

#     print(df.groupby("Churn")[column].describe())

#     df.boxplot(column=column, by="Churn")

#     plt.title(f"{column} vs Churn")
#     plt.suptitle("")
#     plt.xlabel("Churn")
#     plt.ylabel(column)
#     plt.tight_layout()
#     plt.show()

