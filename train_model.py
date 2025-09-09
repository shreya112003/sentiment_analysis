import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score
import pickle

print("✅ Script started running")  # debug print

# 1. Load dataset
df = pd.read_csv("reviews.csv")

# 2. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    df["review"], df["sentiment"], test_size=0.2, random_state=42
)

# 3. Build pipeline (TF-IDF + Naive Bayes)
model = Pipeline([
    ("tfidf", TfidfVectorizer(stop_words="english")),
    ("nb", MultinomialNB())
])

# 4. Train model
model.fit(X_train, y_train)

# 5. Evaluate
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))

# 6. Save model
pickle.dump(model, open("sentiment_model.pkl", "wb"))
print("✅ Model trained and saved as sentiment_model.pkl")

