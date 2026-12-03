import pandas as pd

df = pd.read_csv("Email_Spam_Detection/spam.csv")

print("\nOriginal Dataset Shape:")
print(df.shape)

df = df[['label', 'text']].copy()
df.columns = ['Category', 'Message']

print("\nMissing Values Before Cleaning:")
print(df.isnull().sum())

print("\nTotal Missing Values:")
print(df.isnull().sum().sum())

df['Category'] = df['Category'].fillna('Unknown')
df['Message'] = df['Message'].fillna('')

print("\nMissing Values After Filling:")
print(df.isnull().sum())

print("\nTotal Missing Values After Filling:")
print(df.isnull().sum().sum())

duplicate_before = df.duplicated().sum()

print("\nDuplicate Values Before Removal:")
print(duplicate_before)

df = df.drop_duplicates().copy()

duplicate_after = df.duplicated().sum()

print("\nDuplicate Values After Removal:")
print(duplicate_after)

print("\nDuplicates Removed:")
print(duplicate_before - duplicate_after)

print("\nFinal Cleaned Dataset Shape:")
print(df.shape)

print("\nFinal Cleaned Dataset:")
print(df.head(10))

print("\nFinal Dataset Information:")
print(df.info())

df.to_csv("cleaned_spam.csv", index=False)

print("\nCleaned Dataset Saved Successfully!")