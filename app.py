
import streamlit as st
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# Load data
df = pd.read_excel("Telco_customer_churn.xlsx")
df.columns = df.columns.str.strip()

# Basic cleaning and target
df["Total Charges"] = pd.to_numeric(df["Total Charges"], errors="coerce")
df = df.dropna(subset=["Total Charges"])
df["Churn_flag"] = df["Churn Label"].map({"Yes": 1, "No": 0})

# Features and target
X = df.drop(columns=["CustomerID", "Churn Label", "Churn_flag"])
y = df["Churn_flag"]

cat_cols = X.select_dtypes(include=["object"]).columns
num_cols = X.select_dtypes(include=["int64", "float64"]).columns

X_encoded = pd.get_dummies(X, columns=cat_cols, drop_first=True)

scaler = StandardScaler()
X_encoded[num_cols] = scaler.fit_transform(X_encoded[num_cols])

X_train, X_test, y_train, y_test = train_test_split(
    X_encoded, y, test_size=0.2, random_state=42, stratify=y
)

best_model = RandomForestClassifier(
    n_estimators=200, class_weight="balanced", random_state=42
)
best_model.fit(X_train, y_train)

# --- Streamlit UI ---

st.title("Telco Customer Churn Dashboard")

# Sidebar interactive filters (2 interactive features)
gender_filter = st.sidebar.selectbox(
    "Filter by Gender", options=["All"] + sorted(df["Gender"].unique())
)
contract_filter = st.sidebar.selectbox(
    "Filter by Contract", options=["All"] + sorted(df["Contract"].unique())
)

filtered_df = df.copy()
if gender_filter != "All":
    filtered_df = filtered_df[filtered_df["Gender"] == gender_filter]
if contract_filter != "All":
    filtered_df = filtered_df[filtered_df["Contract"] == contract_filter]

# --- Visualization 1: Churn distribution ---
st.subheader("Churn Distribution")
st.bar_chart(filtered_df["Churn Label"].value_counts())

# --- Visualization 2: Monthly Charges histogram ---
st.subheader("Monthly Charges Histogram")
st.pyplot(filtered_df["Monthly Charges"].hist(bins=30).figure)

# --- Visualization 3: Average Total Charges by Contract ---
st.subheader("Average Total Charges by Contract")
avg_total = filtered_df.groupby("Contract")["Total Charges"].mean()
st.bar_chart(avg_total)

# --- Predictive output from model ---
st.subheader("Predict Churn for Custom Customer")

input_gender = st.selectbox("Gender", sorted(df["Gender"].unique()))
input_contract = st.selectbox("Contract", sorted(df["Contract"].unique()))
input_payment = st.selectbox("Payment Method", sorted(df["Payment Method"].unique()))
input_monthly = st.slider(
    "Monthly Charges",
    float(df["Monthly Charges"].min()),
    float(df["Monthly Charges"].max()),
    float(df["Monthly Charges"].median())
)
input_total = st.slider(
    "Total Charges",
    float(df["Total Charges"].min()),
    float(df["Total Charges"].max()),
    float(df["Total Charges"].median())
)
input_reason = st.selectbox("Churn Reason", sorted(df["Churn Reason"].unique()))

if st.button("Predict Churn"):
    input_df = pd.DataFrame({
        "Gender": [input_gender],
        "Contract": [input_contract],
        "Payment Method": [input_payment],
        "Monthly Charges": [input_monthly],
        "Total Charges": [input_total],
        "Churn Reason": [input_reason]
    })

    input_df_encoded = pd.get_dummies(input_df, columns=cat_cols, drop_first=True)
    input_df_encoded = input_df_encoded.reindex(columns=X_encoded.columns, fill_value=0)
    input_df_encoded[num_cols] = scaler.transform(input_df_encoded[num_cols])

    prob = best_model.predict_proba(input_df_encoded)[0, 1]
    st.metric("Predicted Churn Probability", f"{prob:.2%}")
