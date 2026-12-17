"""
Day 12 – NLP & Classical Text Processing
Train a TF-IDF + Logistic Regression sentiment classifier on Amazon reviews.
"""

import csv
import random
from pathlib import Path

import joblib
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import RegexpTokenizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "Reviews.csv"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "output"
MODEL_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

MODEL_PATH = MODEL_DIR / "day12_sentiment_pipeline.joblib"
TERMS_PATH = OUTPUT_DIR / "day12_informative_terms.csv"
METRICS_PATH = OUTPUT_DIR / "day12_metrics.txt"

# Cap per class so training stays fast on a laptop.
MAX_PER_CLASS = 15000
random.seed(42)

nltk.download("stopwords", quiet=True)
stop_words = set(stopwords.words("english"))
tokenizer = RegexpTokenizer(r"[a-z]+")


def clean_text(text):
    """Lowercase text, tokenize it and remove English stopwords."""
    tokens = tokenizer.tokenize(str(text).lower())
    return " ".join(word for word in tokens if word not in stop_words)


def get_review_and_label(row):
    """Read review text and sentiment from common Amazon CSV formats."""
    text = (
        row.get("Text")
        or row.get("reviewText")
        or row.get("content")
        or row.get("review")
        or ""
    )

    score = row.get("Score") or row.get("overall")
    if score not in (None, ""):
        try:
            score = float(score)
        except ValueError:
            return None, None
        if score <= 2:
            return text, 0
        if score >= 4:
            return text, 1
        return None, None  # Skip neutral 3-star reviews.

    label = row.get("label") or row.get("sentiment")
    if label is not None:
        label = str(label).strip().lower()
        if label in ("0", "negative"):
            return text, 0
        if label in ("1", "positive"):
            return text, 1

    return None, None


def load_reviews():
    """Load a balanced sample using reservoir sampling."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}\nPlace the Amazon reviews CSV at data/Reviews.csv."
        )

    samples = {0: [], 1: []}
    seen = {0: 0, 1: 0}

    with DATA_PATH.open("r", encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            text, label = get_review_and_label(row)
            if label is None or not text.strip():
                continue

            seen[label] += 1
            if len(samples[label]) < MAX_PER_CLASS:
                samples[label].append(text)
            else:
                position = random.randrange(seen[label])
                if position < MAX_PER_CLASS:
                    samples[label][position] = text

    if not samples[0] or not samples[1]:
        raise ValueError(
            "Could not find both positive and negative reviews. "
            "Check that the CSV has Text/Score or content/label columns."
        )

    reviews = samples[0] + samples[1]
    labels = [0] * len(samples[0]) + [1] * len(samples[1])
    combined = list(zip(reviews, labels))
    random.shuffle(combined)
    reviews, labels = zip(*combined)
    return list(reviews), list(labels)


print("Step 1: Loading Amazon reviews ...")
reviews, labels = load_reviews()
print(f"Loaded {len(reviews)} reviews (Negative: {labels.count(0)}, Positive: {labels.count(1)})")

print("\nStep 2: Splitting the dataset ...")
X_train, X_test, y_train, y_test = train_test_split(
    reviews, labels, test_size=0.2, random_state=42, stratify=labels
)

print("\nStep 3: Building TF-IDF and Logistic Regression pipeline ...")
pipeline = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            preprocessor=clean_text,
            lowercase=False,
            max_features=20000,
            ngram_range=(1, 2),
            min_df=2,
        ),
    ),
    ("classifier", LogisticRegression(max_iter=1000)),
])

print("\nStep 4: Training sentiment classifier ...")
pipeline.fit(X_train, y_train)

print("\nStep 5: Evaluating model ...")
predictions = pipeline.predict(X_test)
accuracy = accuracy_score(y_test, predictions)
report = classification_report(y_test, predictions, target_names=["Negative", "Positive"])
matrix = confusion_matrix(y_test, predictions)

print(f"Accuracy: {accuracy:.4f}")
print("\nClassification Report:\n", report)
print("Confusion Matrix:\n", matrix)

with METRICS_PATH.open("w", encoding="utf-8") as file:
    file.write(f"Accuracy: {accuracy:.4f}\n\nClassification Report:\n{report}\nConfusion Matrix:\n{matrix}")

print("\nStep 6: Finding informative terms ...")
terms = pipeline.named_steps["tfidf"].get_feature_names_out()
weights = pipeline.named_steps["classifier"].coef_[0]

with TERMS_PATH.open("w", encoding="utf-8", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["Sentiment", "Term", "Weight"])
    for index in weights.argsort()[-20:][::-1]:
        writer.writerow(["Positive", terms[index], round(float(weights[index]), 4)])
    for index in weights.argsort()[:20]:
        writer.writerow(["Negative", terms[index], round(float(weights[index]), 4)])

print("\nStep 7: Saving sentiment pipeline ...")
joblib.dump(pipeline, MODEL_PATH)

print("\nDay 12 complete!")
print(f"Model saved: {MODEL_PATH}")
print(f"Informative terms saved: {TERMS_PATH}")
print(f"Evaluation saved: {METRICS_PATH}")
