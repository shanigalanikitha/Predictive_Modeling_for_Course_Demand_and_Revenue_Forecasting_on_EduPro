import pandas as pd

FILE_PATH = "data/EduPro_Online_Platform.xlsx"

def load_data():
    users = pd.read_excel(FILE_PATH, sheet_name="Users")
    teachers = pd.read_excel(FILE_PATH, sheet_name="Teachers")
    courses = pd.read_excel(FILE_PATH, sheet_name="Courses")
    transactions = pd.read_excel(FILE_PATH, sheet_name="Transactions")
    return users, teachers, courses, transactions


def prepare_course_level_data():
    users, teachers, courses, transactions = load_data()

    course_summary = transactions.groupby("CourseID").agg(
        EnrollmentCount=("TransactionID", "count"),
        CourseRevenue=("Amount", "sum"),
        AverageRevenue=("Amount", "mean")
    ).reset_index()

    teacher_course = transactions.groupby("CourseID")["TeacherID"].agg(
        lambda x: x.mode()[0]
    ).reset_index()

    data = courses.merge(course_summary, on="CourseID", how="left")
    data = data.merge(teacher_course, on="CourseID", how="left")
    data = data.merge(teachers, on="TeacherID", how="left")

    data["EnrollmentCount"] = data["EnrollmentCount"].fillna(0)
    data["CourseRevenue"] = data["CourseRevenue"].fillna(0)
    data["AverageRevenue"] = data["AverageRevenue"].fillna(0)

    data["PriceBand"] = pd.cut(
    data["CoursePrice"],
    bins=[-1, 0, 100, 300, 10000],
    labels=["Free", "Low", "Medium", "High"]
    )

    data["DurationBucket"] = pd.cut(
        data["CourseDuration"],
        bins=[0, 10, 30, 1000],
        labels=["Short", "Medium", "Long"]
    )

    data["CourseRatingTier"] = pd.cut(
        data["CourseRating"],
        bins=[0, 3, 4, 5],
        labels=["Average", "Good", "Excellent"]
    )

    data["ExperienceBucket"] = pd.cut(
    data["YearsOfExperience"],
    bins=[0, 3, 8, 50],
    labels=["Junior", "Mid", "Senior"]

    )

    data.to_csv("outputs/processed_course_data.csv", index=False)

    print("Processed data created successfully!")
    print("Final Shape:", data.shape)
    print(data.head())

    print("\nFinal Columns:")
    print(data.columns.tolist())

    return data


if __name__ == "__main__":
    prepare_course_level_data()