import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

DATA_PATH = "outputs/processed_course_data.csv"
OUTPUT_DIR = "outputs"

os.makedirs(OUTPUT_DIR, exist_ok=True)

data = pd.read_csv(DATA_PATH)

print("EDA Started...")
print("Dataset Shape:", data.shape)

# 1. Course Category Distribution
plt.figure(figsize=(10, 6))
data["CourseCategory"].value_counts().sort_values().plot(kind="barh")
plt.title("Course Category Distribution")
plt.xlabel("Number of Courses")
plt.ylabel("Course Category")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/course_category_distribution.png")
plt.close()

# 2. Course Type Distribution
plt.figure(figsize=(6, 4))
sns.countplot(data=data, x="CourseType")
plt.title("Course Type Distribution")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/course_type_distribution.png")
plt.close()

# 3. Course Level Distribution
plt.figure(figsize=(7, 4))
sns.countplot(data=data, x="CourseLevel")
plt.title("Course Level Distribution")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/course_level_distribution.png")
plt.close()

# 4. Revenue by Category
plt.figure(figsize=(10, 6))
category_revenue = data.groupby("CourseCategory")["CourseRevenue"].sum().sort_values()
category_revenue.plot(kind="barh")
plt.title("Revenue by Course Category")
plt.xlabel("Total Revenue")
plt.ylabel("Course Category")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/revenue_by_category.png")
plt.close()

# 5. Enrollment by Category
plt.figure(figsize=(10, 6))
category_enroll = data.groupby("CourseCategory")["EnrollmentCount"].sum().sort_values()
category_enroll.plot(kind="barh")
plt.title("Enrollment by Course Category")
plt.xlabel("Total Enrollment")
plt.ylabel("Course Category")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/enrollment_by_category.png")
plt.close()

# 6. Course Price Distribution
plt.figure(figsize=(7, 4))
sns.histplot(data["CoursePrice"], kde=True)
plt.title("Course Price Distribution")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/course_price_distribution.png")
plt.close()

# 7. Course Rating Distribution
plt.figure(figsize=(7, 4))
sns.histplot(data["CourseRating"], kde=True)
plt.title("Course Rating Distribution")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/course_rating_distribution.png")
plt.close()

# 8. Teacher Rating Distribution
plt.figure(figsize=(7, 4))
sns.histplot(data["TeacherRating"], kde=True)
plt.title("Teacher Rating Distribution")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/teacher_rating_distribution.png")
plt.close()

# 9. Top 10 Courses by Revenue
plt.figure(figsize=(10, 5))
top_courses = data.sort_values("CourseRevenue", ascending=False).head(10)
sns.barplot(data=top_courses, x="CourseRevenue", y="CourseName")
plt.title("Top 10 Courses by Revenue")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/top_10_courses_by_revenue.png")
plt.close()

# 10. Correlation Heatmap
plt.figure(figsize=(8, 6))
numeric_data = data.select_dtypes(include=["int64", "float64"])
sns.heatmap(numeric_data.corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/correlation_heatmap.png")
plt.close()

print("EDA completed successfully!")
print("Graphs saved in outputs folder.")