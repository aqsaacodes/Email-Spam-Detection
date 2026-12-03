
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Step 1: Load Dataset
data = pd.read_csv("spam.csv", encoding="latin-1")

print("Original Dataset Shape:")
print(data.shape)

# Step 2: Select Required Columns
data = data[['label', 'text']]

# Step 3: Rename Columns
data.columns = ['Category', 'Message']

# Step 4: Check Missing Values
print("\nMissing Values:")
print(data.isnull().sum())

# Step 5: Remove Missing Values
data = data.dropna()

# Step 6: Check Duplicate Values
print("\nDuplicate Values:")
print(data.duplicated().sum())

# Step 7: Remove Duplicate Values
data = data.drop_duplicates()

# Step 8: Display Cleaned Dataset
print("\nCleaned Dataset:")
print(data.head())

print("\nCleaned Dataset Shape:")
print(data.shape)

# Step 9: Count Spam and Ham
print("\nSpam and Ham Counts:")
print(data['Category'].value_counts())

# Step 10: Data Visualization
counts = data['Category'].value_counts()

plt.figure(figsize=(8, 5))
plt.bar(counts.index, counts.values)
plt.title("Spam vs Ham Email Distribution")
plt.xlabel("Email Category")
plt.ylabel("Number of Emails")
plt.tight_layout()
plt.savefig("spam_ham_distribution.png")
plt.close()

print("\nGraph saved successfully!")

# Step 11: Train-Test Split
X = data['Message']
y = data['Category']

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining and Testing Data:")
print("Training Samples:", len(X_train))
print("Testing Samples:", len(X_test))
print("\nTrain-Test Split Completed Successfully!")

# Step 12: TF-IDF Vectorization
tfidf = TfidfVectorizer(
    stop_words='english',
    max_features=5000
)

X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

print("\nTF-IDF Vectorization Completed!")
print("Training Features:", X_train_tfidf.shape)
print("Testing Features:", X_test_tfidf.shape)


# Step 13: Train and Compare Machine Learning Models

import joblib

models = {
    "Naive Bayes": MultinomialNB(),
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(random_state=42)
}

best_accuracy = 0
best_model = None
best_model_name = ""

print("\nModel Training and Comparison:")

for name, model in models.items():

    model.fit(X_train_tfidf, y_train)
    predictions = model.predict(X_test_tfidf)

    accuracy = accuracy_score(y_test, predictions)

    print("\nModel:", name)
    print("Accuracy:", round(accuracy * 100, 2), "%")

    print("\nClassification Report:")
    print(classification_report(y_test, predictions))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_model = model
        best_model_name = name

# Step 14: Save Best Model and TF-IDF Vectorizer

joblib.dump(best_model, "spam_model.pkl")
joblib.dump(tfidf, "tfidf_vectorizer.pkl")

print("\nBest Model:", best_model_name)
print("Best Accuracy:", round(best_accuracy * 100, 2), "%")

print("\nModel and Vectorizer Saved Successfully!")
