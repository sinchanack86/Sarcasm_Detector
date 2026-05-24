import pandas as pd
import emoji
import nltk
import re
import joblib
from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
from sklearn.pipeline import Pipeline

nltk.download('stopwords', quiet=True)
stop_words = set(stopwords.words('english'))

# ── Cleaning (your original code) ──────────────────────
def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = emoji.replace_emoji(text, replace='')
    words = text.split()
    cleaned = [w for w in words if re.sub(r'^\W+|\W+$', '', w).lower() not in stop_words]
    return ' '.join(cleaned)

# ── Load & prepare data ────────────────────────────────
df = pd.read_csv('sarcasm_training_data_1000_cleaned.csv')
df['comment_text'] = df['comment_text'].apply(clean_text)

X = df['comment_text']
y = df['is_sarcastic']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ── Train ──────────────────────────────────────────────
model = Pipeline([
    ('tfidf', TfidfVectorizer(ngram_range=(1, 2), max_features=10000)),
    ('clf',   LogisticRegression(max_iter=1000))
])
model.fit(X_train, y_train)

# ── Evaluate ───────────────────────────────────────────
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred, target_names=['Not Sarcastic', 'Sarcastic']))

# ── Save model ─────────────────────────────────────────
joblib.dump(model, 'sarcasm_model.pkl')
print("Model saved!")

# ── Test with new comments ─────────────────────────────
while True:
    comment = input("\nEnter a comment (or 'quit' to stop): ")
    if comment.lower() == 'quit':
        break
    cleaned = clean_text(comment)
    pred = model.predict([cleaned])[0]
    print("Prediction:", "Sarcastic" if pred == 1 else "Not Sarcastic")