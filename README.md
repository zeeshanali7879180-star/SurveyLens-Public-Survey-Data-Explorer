# 📊 SurveyLens – Public Survey & Opinion Data Explorer

**Explore survey data, discover insights, and predict income using Machine Learning.**

SurveyLens is an interactive data analysis and machine learning dashboard built with Python and Streamlit. It uses the Adult Census Income dataset to explore demographic information, visualize patterns, evaluate a Logistic Regression model, and make income predictions.

## 🚀 Project Overview

SurveyLens helps users explore public survey data through an interactive dashboard. Users can apply filters, view visualizations, analyze model performance, and test income predictions using different input values.

## ✨ Key Features

- **Interactive Dashboard:** Explore survey data through a user-friendly interface.
- **Demographic Filters:** Filter records by education, gender, and workclass.
- **Data Visualization:** Understand patterns and relationships through charts.
- **Machine Learning:** Uses Logistic Regression for income classification.
- **Model Evaluation:** Displays accuracy, classification report, and confusion matrix.
- **Class-wise Performance:** Analyze model performance for both income classes.
- **Live Prediction:** Enter individual details to generate an income prediction.

## 📊 Dataset Information

The project uses the Adult Census Income dataset.

| Dataset Information | Details |
|---|---|
| Total Records | 32,561 |
| Total Features | 30 |
| Missing Values | 0 |
| Target | Income Classification |

## 🤖 Machine Learning Model

**Algorithm:** Logistic Regression

The model predicts income categories based on available demographic and related features.

### Model Performance

| Metric | Result |
|---|---:|
| Accuracy | 81.74% |
| Correct Predictions | 5,324 |
| Incorrect Predictions | 1,189 |
| Test Samples | 6,513 |
| Recall (≤50K) | 94.7% |
| Recall (>50K) | 40.9% |

*These are the results from the project's reported evaluation run.*

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Joblib

## 📁 Project Structure

```text
SurveyLens/
│
├── app.py
├── survey_clean.csv
├── model.pkl
├── README.md
└── requirements.txt
```

*Note: Replace `model.pkl` with your actual saved model filename if it is different.*

## ⚙️ Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR-USERNAME/SurveyLens-Public-Survey-Data-Explorer.git
```

### 2. Open the Project Folder

```bash
cd SurveyLens-Public-Survey-Data-Explorer
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

If you do not have a requirements file, install the libraries:

```bash
pip install streamlit pandas numpy matplotlib seaborn scikit-learn joblib
```

### 4. Run the Dashboard

```bash
streamlit run app.py
```

The dashboard will open in your browser.

## 🎯 Project Objectives

- Practice real-world data analysis.
- Understand demographic patterns in survey data.
- Apply machine learning to a classification problem.
- Evaluate model performance using standard metrics.
- Build an interactive data science application.

## 👨‍💻 Author

**Zeeshan Ali**

BS Computer Science Student | Aspiring AI & Machine Learning Engineer

GitHub: [zeeshanali7879180-star](https://github.com/zeeshanali7879180-star)

---

⭐ If you find this project useful, consider giving it a star!
