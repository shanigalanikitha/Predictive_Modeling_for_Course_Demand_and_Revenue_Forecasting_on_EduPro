import pandas as pd

DATA_PATH = "outputs/processed_course_data.csv"

data = pd.read_csv(DATA_PATH)

print("Dataset loaded successfully!")
print("Shape:", data.shape)
print("\nColumns:")
print(data.columns.tolist())

features = [
    "CourseCategory",
    "CourseType",
    "CourseLevel",
    "CoursePrice",
    "CourseDuration",
    "CourseRating",
    "YearsOfExperience",
    "TeacherRating",
    "PriceBand",
    "DurationBucket",
    "CourseRatingTier",
    "ExperienceBucket"
]

target_enrollment = "EnrollmentCount"
target_revenue = "CourseRevenue"

X = data[features]
y_enrollment = data[target_enrollment]
y_revenue = data[target_revenue]

print("\nFeatures selected successfully!")
print("X Shape:", X.shape)
print("Enrollment Target Shape:", y_enrollment.shape)
print("Revenue Target Shape:", y_revenue.shape)

X_encoded = pd.get_dummies(X, drop_first=True)

print("\nCategorical columns encoded successfully!")
print("Encoded X Shape:", X_encoded.shape)
print("Encoded Columns:")
print(X_encoded.columns.tolist())


from sklearn.model_selection import train_test_split

X_train, X_test, y_train_enroll, y_test_enroll = train_test_split(
    X_encoded,
    y_enrollment,
    test_size=0.2,
    random_state=42
)

X_train_rev, X_test_rev, y_train_rev, y_test_rev = train_test_split(
    X_encoded,
    y_revenue,
    test_size=0.2,
    random_state=42
)

print("\nTrain-test split completed!")
print("Enrollment Training Data:", X_train.shape)
print("Enrollment Testing Data:", X_test.shape)
print("Revenue Training Data:", X_train_rev.shape)
print("Revenue Testing Data:", X_test_rev.shape)

from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

models = {
    "Linear Regression": LinearRegression(),
    "Ridge Regression": Ridge(),
    "Lasso Regression": Lasso(),
    "Random Forest": RandomForestRegressor(random_state=42),
    "Gradient Boosting": GradientBoostingRegressor(random_state=42)
}

print("\nEnrollment Prediction Model Results:")


results = []

for name, model in models.items():

    model.fit(X_train, y_train_enroll)

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test_enroll, predictions)
    rmse = np.sqrt(mean_squared_error(y_test_enroll, predictions))
    r2 = r2_score(y_test_enroll, predictions)

    results.append({
        "Model": name,
        "MAE": round(mae, 2),
        "RMSE": round(rmse, 2),
        "R2 Score": round(r2, 2)
    })

results_df = pd.DataFrame(results)

print("\nEnrollment Model Comparison")
print(results_df)

results_df.to_csv(
    "outputs/enrollment_model_results.csv",
    index=False
)

print("\nEnrollment model results saved successfully!")


print("\nRevenue Prediction Model Results:")

revenue_results = []

for name, model in models.items():

    model.fit(X_train_rev, y_train_rev)

    revenue_predictions = model.predict(X_test_rev)

    mae = mean_absolute_error(y_test_rev, revenue_predictions)
    rmse = np.sqrt(mean_squared_error(y_test_rev, revenue_predictions))
    r2 = r2_score(y_test_rev, revenue_predictions)

    revenue_results.append({
        "Model": name,
        "MAE": round(mae, 2),
        "RMSE": round(rmse, 2),
        "R2 Score": round(r2, 2)
    })

revenue_results_df = pd.DataFrame(revenue_results)

print("\nRevenue Model Comparison")
print(revenue_results_df)

revenue_results_df.to_csv(
    "outputs/revenue_model_results.csv",
    index=False
)

print("\nRevenue model results saved successfully!")



# -----------------------------
# Save Best Models
# -----------------------------

import joblib
import os

os.makedirs("models", exist_ok=True)

# Best Enrollment Model: Lasso Regression
best_enrollment_model = Lasso()
best_enrollment_model.fit(X_encoded, y_enrollment)

# Best Revenue Model: Ridge Regression
best_revenue_model = Ridge()
best_revenue_model.fit(X_encoded, y_revenue)

joblib.dump(best_enrollment_model, "models/enrollment_model.pkl")
joblib.dump(best_revenue_model, "models/revenue_model.pkl")
joblib.dump(X_encoded.columns.tolist(), "models/model_columns.pkl")

print("\nBest models saved successfully!")
print("Saved files:")
print("models/enrollment_model.pkl")
print("models/revenue_model.pkl")
print("models/model_columns.pkl")