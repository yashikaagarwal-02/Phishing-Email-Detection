import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix
data = pd.read_csv(r"C:\Users\Yashika\OneDrive\Pictures\Desktop\Phishing_Email_Detection\emails.csv")

X = data["text"]
y = data["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", MultinomialNB())
])

model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, predictions))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

while True:
    email = input("\nEnter Email Text (or exit): ")

    if email.lower() == "exit":
        break

    result = model.predict([email])[0]

    if result == "phishing":
        print("⚠️ Phishing Email")
    else:
        print("✅ Safe Email")