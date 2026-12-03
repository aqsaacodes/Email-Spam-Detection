import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("cleaned_spam.csv")

print("\n========== CLEANED DATASET ==========")
print("Dataset Shape:", df.shape)
print(df.head())

X = df['Message']
y = df['Category']

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

train_data = pd.DataFrame({
    'Message': X_train,
    'Category': y_train
})

test_data = pd.DataFrame({
    'Message': X_test,
    'Category': y_test
})

print("\n========== DATA SPLITTING RESULTS ==========")

print("\nTotal Records:", len(df))
print("Training Records:", len(train_data))
print("Testing Records:", len(test_data))

print("\nTraining Percentage:",
      round(len(train_data) / len(df) * 100, 2), "%")

print("Testing Percentage:",
      round(len(test_data) / len(df) * 100, 2), "%")

print("\nTraining Category Counts:")
print(y_train.value_counts())

print("\nTesting Category Counts:")
print(y_test.value_counts())

print("\nTraining Data Preview:")
print(train_data.head())

print("\nTesting Data Preview:")
print(test_data.head())

train_data.to_csv("train_data.csv", index=False)
test_data.to_csv("test_data.csv", index=False)

print("\nTraining and Testing Files Saved Successfully!")