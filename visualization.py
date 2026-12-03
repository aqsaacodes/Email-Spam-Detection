import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("cleaned_spam.csv")
train = pd.read_csv("train_data.csv")
test = pd.read_csv("test_data.csv")

print("Dataset Shape:", df.shape)
print("\nEmail Category Counts:")
print(df['Category'].value_counts())

print("\nTraining Records:", len(train))
print("Testing Records:", len(test))

df['Message_Length'] = df['Message'].astype(str).apply(len)

# Graph 1: Spam vs Ham
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x='Category')
plt.title("Spam vs Ham Email Distribution")
plt.xlabel("Email Category")
plt.ylabel("Number of Emails")
plt.tight_layout()
plt.savefig("spam_ham_distribution.png")
plt.close()

# Graph 2: Training vs Testing
plt.figure(figsize=(7, 5))
plt.bar(['Training Data', 'Testing Data'],
        [len(train), len(test)])
plt.title("Training vs Testing Data Distribution")
plt.xlabel("Dataset Type")
plt.ylabel("Number of Records")
plt.tight_layout()
plt.savefig("train_test_distribution.png")
plt.close()

# Graph 3: Message Length
plt.figure(figsize=(7, 5))
sns.histplot(data=df, x='Message_Length',
             hue='Category', bins=30, kde=True)
plt.title("Email Message Length Distribution")
plt.xlabel("Message Length")
plt.ylabel("Number of Emails")
plt.tight_layout()
plt.savefig("message_length_distribution.png")
plt.close()

print("\nAll 3 Graphs Saved Successfully!")
print("DATA VISUALIZATION COMPLETED!")