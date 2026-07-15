# 📊 Predictive Modeling for Course Demand and Revenue Forecasting on EduPro

## 📖 Project Overview

This project predicts course enrollment demand and course revenue for an online learning platform called **EduPro** using Machine Learning.

The application helps educational platforms make data-driven decisions regarding course planning, pricing strategies, instructor allocation, and revenue forecasting.

---

## 🎯 Objectives

- Predict expected student enrollment.
- Predict expected course revenue.
- Perform Exploratory Data Analysis (EDA).
- Compare multiple Machine Learning models.
- Deploy an interactive Streamlit dashboard.

---

## 🛠 Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Streamlit

---

## 📂 Project Structure

```text
Predictive_Modeling_for_Course_Demand_and_Revenue_Forecasting_on_EduPro
│
├── app/
│   └── app.py
│
├── data/
│   └── EduPro_Online_Platform.xlsx
│
├── models/
│   ├── enrollment_model.pkl
│   ├── revenue_model.pkl
│   └── model_columns.pkl
│
├── outputs/
│   ├── processed_course_data.csv
│   ├── enrollment_model_results.csv
│   ├── revenue_model_results.csv
│   └── EDA graphs
│
├── src/
│   ├── data_preprocessing.py
│   ├── eda.py
│   └── train_model.py
│
├── requirements.txt
└── README.md
```

---

## 📊 Exploratory Data Analysis

The project includes the following visualizations:

- Course Category Distribution
- Course Level Distribution
- Course Price Distribution
- Course Rating Distribution
- Enrollment by Category
- Revenue by Category
- Teacher Rating Distribution
- Top 10 Courses by Revenue
- Correlation Heatmap

---

## 🤖 Machine Learning Models

### Enrollment Prediction

Models Evaluated:

- Linear Regression
- Ridge Regression
- Lasso Regression
- Random Forest Regressor
- Gradient Boosting Regressor

✅ Selected Model: **Lasso Regression**

---

### Revenue Prediction

Models Evaluated:

- Linear Regression
- Ridge Regression
- Lasso Regression
- Random Forest Regressor
- Gradient Boosting Regressor

✅ Selected Model: **Ridge Regression**

---

## 💻 Streamlit Dashboard

The deployed dashboard includes:

- 🏠 Home
- 📊 Dataset Overview
- 📈 EDA Visualizations
- 🎯 Predict Enrollment
- 💰 Predict Revenue
- 📋 Model Comparison
- ℹ️ About Project

---

## 🚀 How to Run

Clone the repository

```bash
git clone https://github.com/shanigalanikitha/Predictive_Modeling_for_Course_Demand_and_Revenue_Forecasting_on_EduPro.git
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run the application

```bash
streamlit run app/app.py
```

---

## 🌐 Live Demo

**Streamlit Application**

https://edupro-demand-revenue-forecasting.streamlit.app

---

## 📈 Results

### Enrollment Prediction

- Best Model: **Lasso Regression**
- MAE: **9.64**
- RMSE: **12.32**
- R² Score: **0.17**

### Revenue Prediction

- Best Model: **Ridge Regression**
- R² Score: **0.97**

---

## 🚀 Future Improvements

- Deep Learning models
- Real-time database integration
- User Authentication
- Cloud database support
- Automated model retraining

---

## 👩‍💻 Author

**Shanigala Nikitha Yadav**

B.Tech – Computer Science Engineering

Machine Learning | Data Science | Artificial Intelligence