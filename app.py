
import streamlit as st
import pandas as pd
import pickle
import plotly.express as px

# PAGE CONFIGURATION
st.set_page_config(
    page_title="Customer Churn Prediction System",
    page_icon="📊",
    layout="wide"
)

# CUSTOM CSS
st.markdown("""
<style>
.main-title {
    font-size: 42px !important;
    font-weight: 800 !important;
    color: #000000 !important;
    line-height: 1.2 !important;
}

[data-testid="stSidebar"] {
    background-color: #172554;
}
[data-testid="stSidebar"] * {
    color: white;
}
</style>
""", unsafe_allow_html=True)

# LOAD MODEL AND DATA
@st.cache_resource
def load_model():
    with open("random_forest_model.pkl", "rb") as file:
        return pickle.load(file)

@st.cache_data
def load_data():
    # Encoded dataset for prediction
    model_df = pd.read_csv("Telco-Customer-Churn_Cleaned.csv")

    # Original dataset for EDA
    eda_df = pd.read_csv("Telco-Customer-Churn.csv")

    eda_df["TotalCharges"] = pd.to_numeric(
        eda_df["TotalCharges"].astype(str).str.strip(),
        errors="coerce"
    )

    eda_df.dropna(subset=["TotalCharges"], inplace=True)

    return model_df, eda_df

model = load_model()
df, eda_df = load_data()

feature_columns = df.drop("Churn", axis=1).columns.tolist()

# SIDEBAR NAVIGATION
st.sidebar.title("📊 Customer Churn Prediction System")
st.sidebar.divider()

page = st.sidebar.radio(
    "Explore",
    [
        "Customer Churn Prediction",
        "Customer Analytics"
    ]
)

st.sidebar.divider()

#ANALYTICS
def churn_rate(column):
    result = (
        eda_df.groupby(column, observed=False)["Churn"]
        .apply(lambda x: (x == "Yes").mean() * 100)
        .reset_index(name="Churn Rate")
    )
    return result

# SECTION 1: CUSTOMER CHURN PREDICTION
if page == "Customer Churn Prediction":

    st.markdown(
        '<p class="main-title">Customer Churn Prediction</p>',
        unsafe_allow_html=True
    )

    st.write(
        "Enter customer details to predict whether the customer "
        "is likely to churn."
    )

    st.divider()

    st.subheader("Customer Information")

    col1, col2 = st.columns(2)

    with col1:
        gender = st.selectbox("Gender", ["Female", "Male"])
        senior_citizen = st.selectbox("Senior Citizen", ["No", "Yes"])
        partner = st.selectbox("Partner", ["No", "Yes"])
        dependents = st.selectbox("Dependents", ["No", "Yes"])

    with col2:
        tenure = st.number_input(
            "Tenure (Months)",
            min_value=0,
            max_value=72,
            value=None
        )

        phone_service = st.selectbox("Phone Service", ["No", "Yes"])
        multiple_lines = st.selectbox(
            "Multiple Lines",
            ["No", "Yes", "No phone service"]
        )

    st.divider()

    st.subheader("Internet and Additional Services")

    col1, col2 = st.columns(2)

    with col1:
        internet_service = st.selectbox(
            "Internet Service",
            ["DSL", "Fiber optic", "No"]
        )

        online_security = st.selectbox(
            "Online Security",
            ["No", "Yes", "No internet service"]
        )

        online_backup = st.selectbox(
            "Online Backup",
            ["No", "Yes", "No internet service"]
        )

        device_protection = st.selectbox(
            "Device Protection",
            ["No", "Yes", "No internet service"]
        )

    with col2:
        tech_support = st.selectbox(
            "Tech Support",
            ["No", "Yes", "No internet service"]
        )

        streaming_tv = st.selectbox(
            "Streaming TV",
            ["No", "Yes", "No internet service"]
        )

        streaming_movies = st.selectbox(
            "Streaming Movies",
            ["No", "Yes", "No internet service"]
        )

    st.divider()

    st.subheader("Contract and Billing Information")

    col1, col2 = st.columns(2)

    with col1:
        contract = st.selectbox(
            "Contract",
            ["Month-to-month", "One year", "Two year"]
        )

        paperless_billing = st.selectbox(
            "Paperless Billing", ["No", "Yes"]
        )

        payment_method = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)"
            ]
        )

    with col2:
        monthly_charges = st.number_input(
            "Monthly Charges",
            min_value=0.0,
            value=None
        )

        total_charges = (
            tenure * monthly_charges
            if tenure is not None and monthly_charges is not None
            else None
        )

        st.number_input(
            "Estimated Total Charges",
            min_value=0.0,
            value=float(total_charges) if total_charges is not None else 0.0,
            disabled=True,
            format="%.2f"
        )


    st.divider()

    if st.button(
        "Predict Customer Churn",
        type="primary",
        use_container_width=True
    ):

        if (
            tenure is None
            or monthly_charges is None
            or total_charges is None
        ):
            st.warning("Please enter Tenure and Monthly Charges.")

        else:
            customer_encoded = pd.DataFrame(
                0,
                index=[0],
                columns=feature_columns
            )

            customer_encoded["SeniorCitizen"] = (
                1 if senior_citizen == "Yes" else 0
            )

            customer_encoded["tenure"] = tenure
            customer_encoded["MonthlyCharges"] = monthly_charges
            customer_encoded["TotalCharges"] = total_charges

            categorical_values = {
                "gender": gender,
                "Partner": partner,
                "Dependents": dependents,
                "PhoneService": phone_service,
                "MultipleLines": multiple_lines,
                "InternetService": internet_service,
                "OnlineSecurity": online_security,
                "OnlineBackup": online_backup,
                "DeviceProtection": device_protection,
                "TechSupport": tech_support,
                "StreamingTV": streaming_tv,
                "StreamingMovies": streaming_movies,
                "Contract": contract,
                "PaperlessBilling": paperless_billing,
                "PaymentMethod": payment_method
            }

            for column, value in categorical_values.items():
                encoded_column = f"{column}_{value}"

                if encoded_column in customer_encoded.columns:
                    customer_encoded[encoded_column] = 1

            prediction = model.predict(customer_encoded)[0]
            probability = model.predict_proba(customer_encoded)[0][1]

            st.divider()
            st.subheader("Prediction Result")

            if prediction == 1:
                st.error("Customer is likely to churn.")
            else:
                st.success("Customer is likely to stay.")

            st.metric(
                "Estimated Churn Probability",
                f"{probability * 100:.2f}%"
            )

            st.progress(float(probability))


# SECTION 2: CUSTOMER ANALYTICS

elif page == "Customer Analytics":

    st.markdown(
        '<p class="main-title">Customer Data Analysis</p>',
        unsafe_allow_html=True
    )

    st.write(
        "Explore customer characteristics and "
        "the factors associated with customer churn."
    )

    st.divider()

    # DATASET SUMMARY

    st.subheader("Dataset Summary")

    total = len(eda_df)
    churned = (eda_df["Churn"] == "Yes").sum()
    retained = (eda_df["Churn"] == "No").sum()
    churn_rate_value = churned / total * 100

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Customers", f"{total:,}")
    c2.metric("Churned Customers", f"{churned:,}")
    c3.metric("Retained Customers", f"{retained:,}")
    c4.metric("Churn Rate", f"{churn_rate_value:.2f}%")

    st.divider()

    # CHURN DISTRIBUTION

    st.subheader("1. Customer Churn Distribution")

    distribution = (
        eda_df["Churn"]
        .value_counts()
        .reset_index()
    )

    distribution.columns = ["Churn", "Customers"]

    fig = px.pie(
        distribution,
        names="Churn",
        values="Customers",
        hole=0.5,
        color="Churn",
        color_discrete_map={
            "Yes": "#ef4444",
            "No": "#16a34a"
        }
    )

    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # CATEGORICAL FEATURE ANALYSIS

    st.subheader("2. Churn Analysis by Customer Attributes")

    categorical_features = [
        "gender",
        "SeniorCitizen",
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

    selected_feature = st.selectbox(
        "Select a customer attribute",
        categorical_features
    )

    feature_data = churn_rate(selected_feature)

    fig = px.bar(
        feature_data,
        x=selected_feature,
        y="Churn Rate",
        color=selected_feature,
        text_auto=".2f",
        title=f"Churn Rate by {selected_feature}"
    )

    fig.update_layout(
        yaxis_title="Churn Rate (%)",
        showlegend=False
    )

    st.plotly_chart(fig, use_container_width=True)

    st.divider()

   
    # DATASET PREVIEW

    with st.expander("View Dataset"):

        st.dataframe(
            eda_df.drop(columns=["Churn_Number"], errors="ignore"),
            use_container_width=True,
            hide_index=True
        )
