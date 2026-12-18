
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load dataset
df = pd.read_csv("coursea_data.csv")

# Remove unnecessary column
df = df.drop(columns=["Unnamed: 0"], errors="ignore")

# Clean data
df["course_title"] = df["course_title"].fillna("")
df["course_organization"] = df["course_organization"].fillna("")
df["course_difficulty"] = df["course_difficulty"].fillna("")
df["course_Certificate_type"] = df["course_Certificate_type"].fillna("")

df["course_rating"] = pd.to_numeric(
    df["course_rating"], errors="coerce"
)

# Prepare features
df["features"] = (
    df["course_title"] + " " +
    df["course_title"] + " " +
    df["course_organization"] + " " +
    df["course_difficulty"] + " " +
    df["course_Certificate_type"]
)

# TF-IDF
tfidf = TfidfVectorizer(stop_words="english")
matrix = tfidf.fit_transform(df["features"])

# Cosine similarity
similarity = cosine_similarity(matrix)

# USER PREFERENCES
print("\n====================================")
print("   COURSERA RECOMMENDATION SYSTEM")
print("====================================")

print("\n1. What subject interests you?")
print("Examples: Python, Data Science, Business, Marketing")

interest = input("Your interest: ").strip()

print("\n2. Select difficulty:")
print("1. Beginner")
print("2. Intermediate")
print("3. Advanced")
print("4. Mixed")
print("5. Any")

difficulty_options = {
    "1": "Beginner",
    "2": "Intermediate",
    "3": "Advanced",
    "4": "Mixed",
    "5": "Any"
}

difficulty = input("Your choice: ").strip()
difficulty = difficulty_options.get(difficulty, "Any")

print("\n3. Preferred certificate:")
print("1. Course")
print("2. Specialization")
print("3. Professional Certificate")
print("4. Any")

certificate_options = {
    "1": "COURSE",
    "2": "SPECIALIZATION",
    "3": "PROFESSIONAL CERTIFICATE",
    "4": "Any"
}

certificate = input("Your choice: ").strip()
certificate = certificate_options.get(certificate, "Any")

print("\n4. Minimum rating:")
print("1. 4.0")
print("2. 4.5")
print("3. 4.7")
print("4. Any")

rating_options = {
    "1": 4.0,
    "2": 4.5,
    "3": 4.7,
    "4": 0
}

rating_choice = input("Your choice: ").strip()
min_rating = rating_options.get(rating_choice, 0)

print("\n5. Prefer popular courses?")
popular = input("Enter yes or no: ").strip().lower()

# RECOMMENDATION ENGINE

# Find courses matching the user's interest
interest_vector = tfidf.transform([interest])

interest_scores = cosine_similarity(
    interest_vector, matrix
).flatten()

# Calculate preference scores
results = []

for i, row in df.iterrows():

    # Difficulty preference
    difficulty_score = (
        1 if difficulty == "Any"
        or row["course_difficulty"].lower() == difficulty.lower()
        else 0
    )

    # Certificate preference
    certificate_score = (
        1 if certificate == "Any"
        or row["course_Certificate_type"].upper() == certificate
        else 0
    )

    # Rating preference
    rating = row["course_rating"]

    if pd.isna(rating) or rating < min_rating:
        continue

    # Popularity score
    enrolled = pd.to_numeric(
        row["course_students_enrolled"], errors="coerce"
    )

    popularity_score = (
        0 if pd.isna(enrolled)
        else enrolled
    )

    # Normalize popularity
    max_enrolled = pd.to_numeric(
        df["course_students_enrolled"], errors="coerce"
    ).max()

    popularity_score = (
        popularity_score / max_enrolled
        if max_enrolled > 0 else 0
    )

    # Final weighted score
    final_score = (
        interest_scores[i] * 0.50 +
        difficulty_score * 0.20 +
        certificate_score * 0.15 +
        (rating / 5) * 0.10 +
        (popularity_score if popular == "yes" else 0.5) * 0.05
    )

    results.append((i, final_score))

# Sort recommendations
results.sort(key=lambda x: x[1], reverse=True)

# DISPLAY RESULTS
print("\n====================================")
print("       YOUR RECOMMENDED COURSES")
print("====================================")

if not results:
    print("No courses match your preferences.")

else:
    for rank, (index, score) in enumerate(results[:5], 1):

        course = df.iloc[index]

        print(f"\n{rank}. {course['course_title']}")
        print("Organization:", course["course_organization"])
        print("Difficulty:", course["course_difficulty"])
        print("Certificate:", course["course_Certificate_type"])
        print("Rating:", course["course_rating"])
        print("Match Score:", round(score * 100, 2), "%")

print("\nThank you for using our system!")
