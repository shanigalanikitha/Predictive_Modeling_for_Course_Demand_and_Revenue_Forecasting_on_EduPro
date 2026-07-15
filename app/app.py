from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


# ---------------------------------------------------------
# Application Configuration
# ---------------------------------------------------------

st.set_page_config(
    page_title="EduPro Demand & Revenue Forecasting",
    page_icon="📊",
    layout="wide"
)


# ---------------------------------------------------------
# File Paths
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_ROOT / "outputs" / "processed_course_data.csv"
ENROLLMENT_RESULTS_PATH = (
    PROJECT_ROOT / "outputs" / "enrollment_model_results.csv"
)
REVENUE_RESULTS_PATH = (
    PROJECT_ROOT / "outputs" / "revenue_model_results.csv"
)

ENROLLMENT_MODEL_PATH = (
    PROJECT_ROOT / "models" / "enrollment_model.pkl"
)
REVENUE_MODEL_PATH = (
    PROJECT_ROOT / "models" / "revenue_model.pkl"
)
MODEL_COLUMNS_PATH = (
    PROJECT_ROOT / "models" / "model_columns.pkl"
)


# ---------------------------------------------------------
# Load Data and Models
# ---------------------------------------------------------

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def load_models():
    enrollment_model = joblib.load(ENROLLMENT_MODEL_PATH)
    revenue_model = joblib.load(REVENUE_MODEL_PATH)
    model_columns = joblib.load(MODEL_COLUMNS_PATH)

    return enrollment_model, revenue_model, model_columns


data = load_data()

enrollment_model, revenue_model, model_columns = load_models()


# ---------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------

def get_price_band(course_price):
    if course_price == 0:
        return "Free"
    if course_price <= 100:
        return "Low"
    if course_price <= 300:
        return "Medium"
    return "High"


def get_duration_bucket(course_duration):
    if course_duration <= 10:
        return "Short"
    if course_duration <= 30:
        return "Medium"
    return "Long"


def get_rating_tier(course_rating):
    if course_rating <= 3:
        return "Average"
    if course_rating <= 4:
        return "Good"
    return "Excellent"


def get_experience_bucket(years_of_experience):
    if years_of_experience <= 3:
        return "Junior"
    if years_of_experience <= 8:
        return "Mid"
    return "Senior"


def prepare_model_input(
    course_category,
    course_type,
    course_level,
    course_price,
    course_duration,
    course_rating,
    years_of_experience,
    teacher_rating
):
    input_data = pd.DataFrame({
        "CourseCategory": [course_category],
        "CourseType": [course_type],
        "CourseLevel": [course_level],
        "CoursePrice": [course_price],
        "CourseDuration": [course_duration],
        "CourseRating": [course_rating],
        "YearsOfExperience": [years_of_experience],
        "TeacherRating": [teacher_rating],
        "PriceBand": [get_price_band(course_price)],
        "DurationBucket": [get_duration_bucket(course_duration)],
        "CourseRatingTier": [get_rating_tier(course_rating)],
        "ExperienceBucket": [
            get_experience_bucket(years_of_experience)
        ]
    })

    input_encoded = pd.get_dummies(input_data)

    input_encoded = input_encoded.reindex(
        columns=model_columns,
        fill_value=0
    )

    return input_encoded


def show_prediction_inputs(prefix):
    col1, col2 = st.columns(2)

    with col1:
        course_category = st.selectbox(
            "Course Category",
            sorted(data["CourseCategory"].dropna().unique()),
            key=f"{prefix}_category"
        )

        course_type = st.selectbox(
            "Course Type",
            sorted(data["CourseType"].dropna().unique()),
            key=f"{prefix}_type"
        )

        course_level = st.selectbox(
            "Course Level",
            sorted(data["CourseLevel"].dropna().unique()),
            key=f"{prefix}_level"
        )

        course_price = st.number_input(
            "Course Price",
            min_value=0.0,
            value=500.0,
            step=50.0,
            key=f"{prefix}_price"
        )

    with col2:
        course_duration = st.number_input(
            "Course Duration",
            min_value=1.0,
            value=30.0,
            step=1.0,
            key=f"{prefix}_duration"
        )

        course_rating = st.slider(
            "Course Rating",
            min_value=1.0,
            max_value=5.0,
            value=4.0,
            step=0.1,
            key=f"{prefix}_course_rating"
        )

        years_of_experience = st.number_input(
            "Instructor Experience",
            min_value=0.0,
            value=5.0,
            step=1.0,
            key=f"{prefix}_experience"
        )

        teacher_rating = st.slider(
            "Teacher Rating",
            min_value=1.0,
            max_value=5.0,
            value=4.0,
            step=0.1,
            key=f"{prefix}_teacher_rating"
        )

    return prepare_model_input(
        course_category=course_category,
        course_type=course_type,
        course_level=course_level,
        course_price=course_price,
        course_duration=course_duration,
        course_rating=course_rating,
        years_of_experience=years_of_experience,
        teacher_rating=teacher_rating
    )


def display_eda_image(title, filename):
    image_path = PROJECT_ROOT / "outputs" / filename

    st.subheader(title)

    if image_path.exists():
        st.image(
            str(image_path),
            width="stretch"
        )
    else:
        st.warning(f"Image not found: {filename}")


# ---------------------------------------------------------
# Sidebar Navigation
# ---------------------------------------------------------

st.sidebar.title("EduPro Dashboard")

page = st.sidebar.radio(
    "Select Page",
    [
        "🏠 Home",
        "📊 Dataset Overview",
        "📈 EDA Visualizations",
        "🎯 Predict Enrollment",
        "💰 Predict Revenue",
        "📋 Model Comparison",
        "ℹ️ About Project"
    ]
)


# ---------------------------------------------------------
# Home Page
# ---------------------------------------------------------

if page == "🏠 Home":
    st.title(
        "Predictive Modeling for Course Demand and "
        "Revenue Forecasting on EduPro"
    )

    st.write("""
    This project uses machine learning to estimate course enrollment
    demand and course revenue for the EduPro online learning platform.
    """)

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Courses",
        data["CourseID"].nunique()
    )

    col2.metric(
        "Total Categories",
        data["CourseCategory"].nunique()
    )

    col3.metric(
        "Total Enrollment",
        f"{int(data['EnrollmentCount'].sum()):,}"
    )

    col4.metric(
        "Total Revenue",
        f"₹{data['CourseRevenue'].sum():,.0f}"
    )

    st.subheader("Project Objective")

    st.write("""
    The objective is to help EduPro make data-driven decisions
    about future course launches, pricing strategies, instructor
    planning and resource allocation.
    """)

    st.subheader("Main Predictive Targets")

    target_col1, target_col2 = st.columns(2)

    with target_col1:
        st.info("""
        **Enrollment Count**

        Predicts the expected number of learners who may enroll
        in a course.
        """)

    with target_col2:
        st.info("""
        **Course Revenue**

        Predicts the expected total revenue generated by a course.
        """)

    st.subheader("Project Workflow")

    st.write("""
    Data Collection → Data Preprocessing → Feature Engineering →
    Exploratory Data Analysis → Model Training → Evaluation →
    Prediction Dashboard
    """)


# ---------------------------------------------------------
# Dataset Overview Page
# ---------------------------------------------------------

elif page == "📊 Dataset Overview":
    st.title("📊 Dataset Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Rows", data.shape[0])
    col2.metric("Columns", data.shape[1])
    col3.metric(
        "Missing Values",
        int(data.isnull().sum().sum())
    )

    st.subheader("Processed Course-Level Dataset")

    st.dataframe(
        data,
        width="stretch"
    )

    st.subheader("Column Information")

    column_information = pd.DataFrame({
        "Column": data.columns,
        "Data Type": data.dtypes.astype(str).values,
        "Missing Values": data.isnull().sum().values,
        "Unique Values": data.nunique().values
    })

    st.dataframe(
        column_information,
        width="stretch"
    )

    st.subheader("Numerical Summary")

    st.dataframe(
        data.describe(),
        width="stretch"
    )


# ---------------------------------------------------------
# EDA Page
# ---------------------------------------------------------

elif page == "📈 EDA Visualizations":
    st.title("📈 Exploratory Data Analysis")

    st.write("""
    These visualizations help identify course distribution,
    enrollment patterns, revenue performance and relationships
    between important numerical features.
    """)

    display_eda_image(
        "Course Category Distribution",
        "course_category_distribution.png"
    )

    display_eda_image(
        "Course Type Distribution",
        "course_type_distribution.png"
    )

    display_eda_image(
        "Course Level Distribution",
        "course_level_distribution.png"
    )

    display_eda_image(
        "Course Price Distribution",
        "course_price_distribution.png"
    )

    display_eda_image(
        "Course Rating Distribution",
        "course_rating_distribution.png"
    )

    display_eda_image(
        "Enrollment by Category",
        "enrollment_by_category.png"
    )

    display_eda_image(
        "Revenue by Category",
        "revenue_by_category.png"
    )

    display_eda_image(
        "Teacher Rating Distribution",
        "teacher_rating_distribution.png"
    )

    display_eda_image(
        "Top 10 Courses by Revenue",
        "top_10_courses_by_revenue.png"
    )

    display_eda_image(
        "Correlation Heatmap",
        "correlation_heatmap.png"
    )


# ---------------------------------------------------------
# Enrollment Prediction Page
# ---------------------------------------------------------

elif page == "🎯 Predict Enrollment":
    st.title("🎯 Predict Course Enrollment")

    st.write("""
    Enter the course and instructor details below to estimate
    the expected number of student enrollments.
    """)

    enrollment_input = show_prediction_inputs(
        prefix="enrollment"
    )

    if st.button(
        "Predict Enrollment",
        type="primary",
        width="stretch"
    ):
        predicted_enrollment = enrollment_model.predict(
            enrollment_input
        )[0]

        predicted_enrollment = max(
            0,
            round(predicted_enrollment)
        )

        st.success(
            f"Predicted Enrollment: "
            f"{predicted_enrollment:,} students"
        )

        st.caption(
            "The enrollment prediction is generated using "
            "the saved Lasso Regression model."
        )

    st.warning("""
    The enrollment model has an R² score of 0.17 because only
    60 course-level records were available after aggregation.
    The result should be treated as an experimental estimate.
    """)


# ---------------------------------------------------------
# Revenue Prediction Page
# ---------------------------------------------------------

elif page == "💰 Predict Revenue":
    st.title("💰 Predict Course Revenue")

    st.write("""
    Enter the course and instructor details below to estimate
    the expected revenue generated by the course.
    """)

    revenue_input = show_prediction_inputs(
        prefix="revenue"
    )

    if st.button(
        "Predict Revenue",
        type="primary",
        width="stretch"
    ):
        predicted_revenue = revenue_model.predict(
            revenue_input
        )[0]

        predicted_revenue = max(
            0,
            predicted_revenue
        )

        st.success(
            f"Predicted Revenue: "
            f"₹{predicted_revenue:,.2f}"
        )

        st.caption(
            "The revenue prediction is generated using "
            "the saved Ridge Regression model."
        )


# ---------------------------------------------------------
# Model Comparison Page
# ---------------------------------------------------------

elif page == "📋 Model Comparison":
    st.title("📋 Machine Learning Model Comparison")

    enrollment_results = pd.read_csv(
        ENROLLMENT_RESULTS_PATH
    )

    revenue_results = pd.read_csv(
        REVENUE_RESULTS_PATH
    )

    st.subheader("Enrollment Prediction Results")

    st.dataframe(
        enrollment_results,
        width="stretch",
        hide_index=True
    )

    st.success("""
    **Selected Enrollment Model: Lasso Regression**

    MAE: 9.64 | RMSE: 12.32 | R² Score: 0.17
    """)

    st.subheader("Revenue Prediction Results")

    st.dataframe(
        revenue_results,
        width="stretch",
        hide_index=True
    )

    st.success("""
    **Selected Revenue Model: Ridge Regression**

    MAE: 3294.64 | RMSE: 4132.30 | R² Score: 0.98
    """)

    st.subheader("Metric Explanation")

    st.write("""
    **MAE — Mean Absolute Error:**  
    Measures the average difference between actual and predicted
    values. A lower value is better.

    **RMSE — Root Mean Squared Error:**  
    Gives greater importance to large prediction errors. A lower
    value is better.

    **R² Score:**  
    Measures how much variation in the target is explained by the
    model. A score closer to 1 is better.
    """)


# ---------------------------------------------------------
# About Project Page
# ---------------------------------------------------------

elif page == "ℹ️ About Project":
    st.title("ℹ️ About the Project")

    st.subheader("Project Title")

    st.write("""
    Predictive Modeling for Course Demand and Revenue Forecasting
    on EduPro
    """)

    st.subheader("Problem Statement")

    st.write("""
    EduPro lacks predictive models for estimating course enrollment
    demand and revenue. Course planning currently depends mainly on
    historical intuition instead of data-driven forecasting.

    This project develops machine learning models that use course
    attributes, instructor information and historical transaction
    performance to estimate future enrollment and revenue.
    """)

    st.subheader("Dataset")

    st.write("""
    The original Excel dataset contains four sheets:

    - Users
    - Teachers
    - Courses
    - Transactions

    Transactions were aggregated at course level and merged with
    course and teacher information to create the final modeling
    dataset.
    """)

    st.subheader("Feature Engineering")

    st.write("""
    The following engineered features were created:

    - Price Band
    - Duration Bucket
    - Course Rating Tier
    - Instructor Experience Bucket
    - Enrollment Count
    - Course Revenue
    - Average Revenue
    """)

    st.subheader("Models Evaluated")

    st.write("""
    - Linear Regression
    - Ridge Regression
    - Lasso Regression
    - Random Forest Regressor
    - Gradient Boosting Regressor
    """)

    st.subheader("Technologies Used")

    st.write("""
    Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn,
    Joblib, OpenPyXL and Streamlit.
    """)

    st.subheader("Business Benefits")

    st.write("""
    This application can help EduPro:

    - Estimate future course enrollment
    - Forecast expected course revenue
    - Identify high-performing course categories
    - Improve pricing decisions
    - Plan instructor and course resources
    - Support data-driven course launch decisions
    """)

    st.subheader("Project Limitation")

    st.warning("""
    The final course-level dataset contains only 60 records.
    Therefore, the enrollment model has limited predictive strength.
    More historical course and transaction data would improve model
    reliability and generalization.
    """)