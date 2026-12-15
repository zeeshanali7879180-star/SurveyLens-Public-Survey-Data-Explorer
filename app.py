
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# PAGE CONFIGURATION
st.set_page_config(
    page_title="SurveyLens Dashboard",
    page_icon="📊",
    layout="wide"
)

# LOAD DATA AND MODEL
@st.cache_data
def load_data():
    return pd.read_csv(r"C:\Users\HP\Downloads\survey_clean.csv")

@st.cache_resource
def load_model():
    return joblib.load("models/surveylens_model.pkl")

df = load_data()
model = load_model()

# HEADER
st.title("📊 SurveyLens")
st.subheader("Public Survey & Opinion Data Explorer")

st.write(
    "An interactive dashboard for exploring "
    "Adult Census Income data and machine learning predictions."
)

st.divider()

# DATASET SUMMARY
st.header("📌 Dataset Overview")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Total Records", f"{len(df):,}")

with col2:
    st.metric("Total Features", len(df.columns))

with col3:
    st.metric("Missing Values", int(df.isnull().sum().sum()))

st.divider()

# SIDEBAR FILTERS
st.sidebar.header("Dashboard Filters")

education_options = sorted(df["education"].dropna().unique())

selected_education = st.sidebar.multiselect(
    "Select Education",
    education_options,
    default=education_options
)

# GENDER FILTER
df["sex"] = np.select(
    [
        df["sex_female"] == 1,
        df["sex_male"] == 1
    ],
    [
        "Female",
        "Male"
    ],
    default="Unknown"
)

sex_options = sorted(df["sex"].unique())

selected_sex = st.sidebar.multiselect(
    "Select Gender",
    sex_options,
    default=sex_options
)

# RECONSTRUCT WORKCLASS
workclass_cols = [
    col for col in df.columns
    if col.startswith("workclass_")
]

if not workclass_cols:
    st.error("Workclass encoded columns were not found.")
    st.write("Available columns:", df.columns.tolist())
    st.stop()

df["workclass"] = df[workclass_cols].idxmax(axis=1)

df["workclass"] = df["workclass"].str.replace(
    "workclass_", "", regex=False
)

workclass_options = sorted(df["workclass"].unique())

selected_workclass = st.sidebar.multiselect(
    "Select Workclass",
    workclass_options,
    default=workclass_options
)

# FILTER DATA
filtered_df = df[
    (df["education"].isin(selected_education)) &
    (df["sex"].isin(selected_sex)) &
    (df["workclass"].isin(selected_workclass))
]

# FILTERED RESULTS
st.header("📈 Filtered Dataset Analysis")

st.metric("Filtered Records", f"{len(filtered_df):,}")

if filtered_df.empty:
    st.warning("No records match the selected filters.")
else:
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Income Distribution")

        income_counts = filtered_df["income"].value_counts()

        fig, ax = plt.subplots(figsize=(7, 4))

        income_counts.plot(
            kind="bar",
            ax=ax,
            color=["skyblue", "orange"]
        )

        ax.set_xlabel("Income Category")
        ax.set_ylabel("Number of People")
        ax.set_title("Income Distribution")

        st.pyplot(fig)
        plt.close(fig)

    with col2:
        st.subheader("Average Working Hours")

        hours = filtered_df.groupby(
            "income"
        )["hours_per_week"].mean()

        fig, ax = plt.subplots(figsize=(7, 4))

        hours.plot(kind="bar", ax=ax)

        ax.set_ylabel("Average Hours")
        ax.set_title("Working Hours by Income")

        st.pyplot(fig)
        plt.close(fig)

    # GROUPED STATISTICS
    st.subheader("Grouped Statistical Analysis")

    grouped = filtered_df.groupby("income")[
        ["age", "education_num", "hours_per_week"]
    ].agg(["mean", "median", "count"])

    st.dataframe(grouped, use_container_width=True)

st.divider()

# MODEL PERFORMANCE
st.header("🤖 Machine Learning Model Performance")

st.write("Model: Logistic Regression")

# PERFORMANCE METRICS
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Model Accuracy", "81.74%")

with col2:
    st.metric("Correct Predictions", "5,324")

with col3:
    st.metric("Incorrect Predictions", "1,189")

with col4:
    st.metric("Test Records", "6,513")

st.progress(0.8174)

st.divider()

# CONFUSION MATRIX
st.subheader("📊 Confusion Matrix Heatmap")

cm = np.array([
    [4683, 262],
    [927, 641]
])

fig, ax = plt.subplots(figsize=(8, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["<=50K", ">50K"],
    yticklabels=["<=50K", ">50K"],
    linewidths=1,
    ax=ax
)

ax.set_xlabel("Predicted Income")
ax.set_ylabel("Actual Income")
ax.set_title("Logistic Regression Confusion Matrix")

st.pyplot(fig)
plt.close(fig)

st.divider()

# CLASSIFICATION REPORT
st.subheader("📈 Classification Report")

report = pd.DataFrame(
    {
        "Precision": [0.835, 0.710],
        "Recall": [0.947, 0.409],
        "F1-Score": [0.887, 0.519]
    },
    index=["<=50K", ">50K"]
)

st.dataframe(
    report.style.format("{:.3f}"),
    use_container_width=True
)

# CLASSIFICATION METRICS CHART
st.subheader("📊 Class-wise Performance Comparison")

st.bar_chart(report)

st.divider()

# MODEL INTERPRETATION
st.subheader("🧠 Model Interpretation")

st.write("""
The Logistic Regression model achieved 81.74% accuracy
on the test dataset.

The model performs better at identifying the <=50K
income category than the >50K category.
""")

col1, col2 = st.columns(2)

with col1:
    st.info(
        "**Lower Income (<=50K)**\n\n"
        "Recall: 94.7%\n\n"
        "The model identifies most lower-income records correctly."
    )

with col2:
    st.warning(
        "**Higher Income (>50K)**\n\n"
        "Recall: 40.9%\n\n"
        "The model misses many higher-income records."
    )

st.divider()

# LIVE INCOME PREDICTION
st.header("🔮 Live Income Prediction")

st.write(
    "Enter personal and financial information "
    "to predict the income category using Logistic Regression."
)

with st.container(border=True):

    st.subheader("📝 Enter Your Information")

    with st.form("prediction_form"):

        col1, col2 = st.columns(2)

        with col1:
            age = st.slider(
                "Age", 17, 90, 30
            )

            education_num = st.slider(
                "Education Number", 1, 16, 10
            )

            hours = st.slider(
                "Hours Per Week", 1, 99, 40
            )

        with col2:
            capital_gain = st.number_input(
                "Capital Gain",
                min_value=0,
                value=0,
                step=100
            )

            capital_loss = st.number_input(
                "Capital Loss",
                min_value=0,
                value=0,
                step=100
            )

        submitted = st.form_submit_button(
            "🚀 Predict Income",
            use_container_width=True
        )

if submitted:

    input_data = pd.DataFrame(
        [[age, education_num, hours, capital_gain, capital_loss]],
        columns=[
            "age",
            "education_num",
            "hours_per_week",
            "capital_gain",
            "capital_loss"
        ]
    )

    prediction = model.predict(input_data)[0]

    st.divider()
    st.subheader("📊 Prediction Result")

    col1, col2 = st.columns(2)

    with col1:
        st.write("Predicted Income Category")

        if str(prediction).strip().lower() == ">50k":
            st.success("💰 Income: >50K")
        else:
            st.info("Income: <=50K")

    with col2:
        if hasattr(model, "predict_proba"):

            probabilities = model.predict_proba(input_data)[0]
            confidence = max(probabilities) * 100

            st.metric(
                "Model Confidence",
                f"{confidence:.2f}%"
            )

    st.subheader("📋 Input Summary")

    st.dataframe(
        input_data,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Model confidence is an estimated probability, "
        "not a guarantee of prediction accuracy."
    )

# FOOTER
st.divider()

st.caption(
    "SurveyLens | Data Science Internship Project | "
    "Built with Python, Pandas, Scikit-learn and Streamlit"
)
