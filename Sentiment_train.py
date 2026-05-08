import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
import pickle

# ----------------------------------------------------------
# 1. INITIAL SETUP
# ----------------------------------------------------------
print("🚀 Starting Sentiment Training Script...\n")

nltk.download('stopwords')

# --- Load the dataset ---
csv_path = r"C:\Users\Vinodini\OneDrive\Documents\sentiment_project\dataset\Amazon_Reviews.csv"
print(f"1) Loading CSV: {csv_path}")

df = pd.read_csv(csv_path)
print(f"✅ Loaded rows: {len(df)}")
print("Columns:", df.columns.tolist())

print("\n---- First 5 rows (review snippet) ----")
print(df['Review Text'].head())

# ----------------------------------------------------------
# 2. CLEAN & PREPROCESS RATINGS
# ----------------------------------------------------------
# Some ratings are like: "Rated 1 out of 5 stars"
# Extract numeric rating (1–5)
df['Rating'] = df['Rating'].astype(str).str.extract(r'(\d)').astype(float)

# Drop rows with no valid rating
df = df.dropna(subset=['Rating'])

print(f"\nRows after dropping NaN ratings: {len(df)}")

# ----------------------------------------------------------
# 3. CREATE SENTIMENT LABELS
# ----------------------------------------------------------
def get_sentiment(rating):
    if rating >= 4:
        return 'positive'
    elif rating <= 2:
        return 'negative'
    else:
        return 'neutral'

df['Sentiment'] = df['Rating'].apply(get_sentiment)

print("\n✅ Sentiment labels created:")
print(df['Sentiment'].value_counts())

# ----------------------------------------------------------
# 4. CLEAN TEXT DATA
# ----------------------------------------------------------
stop_words = set(stopwords.words('english'))

def clean_text(text):
    # Handle missing values
    if not isinstance(text, str):
        return ""
    # Lowercase
    text = text.lower()
    # Remove special characters, numbers, etc.
    text = re.sub(r'[^a-z\s]', '', text)
    # Remove stopwords
    words = [word for word in text.split() if word not in stop_words]
    return " ".join(words)

print("\nCleaning review text...")
df['Cleaned_Text'] = df['Review Text'].apply(clean_text)

# Drop empty reviews after cleaning
df = df[df['Cleaned_Text'].str.strip() != ""]

print(f"✅ Total samples after cleaning: {len(df)}")

if len(df) < 10:
    print("\n❌ ERROR: Too few usable rows after cleaning. Check if 'Review Text' column has valid text.")
    exit()

# ----------------------------------------------------------
# 5. FEATURE EXTRACTION (TF-IDF)
# ----------------------------------------------------------
print("\nVectorizing text using TF-IDF...")
vectorizer = TfidfVectorizer(max_features=5000)
X = vectorizer.fit_transform(df['Cleaned_Text'])
y = df['Sentiment']

# ----------------------------------------------------------
# 6. TRAIN-TEST SPLIT
# ----------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"\nTraining samples: {X_train.shape[0]}, Testing samples: {X_test.shape[0]}")

# ----------------------------------------------------------
# 7. TRAIN MODEL
# ----------------------------------------------------------
print("\nTraining Logistic Regression model...")
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# ----------------------------------------------------------
# 8. EVALUATE MODEL
# ----------------------------------------------------------
y_pred = model.predict(X_test)
print("\n✅ Model training completed successfully!\n")
print("=== Classification Report ===")
print(classification_report(y_test, y_pred))

# ----------------------------------------------------------
# 9. SAVE MODEL & VECTORIZER
# ----------------------------------------------------------
pickle.dump(model, open("sentiment_model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))

print("\n💾 Model and vectorizer saved successfully as:")
print(" - sentiment_model.pkl")
print(" - vectorizer.pkl")

print("\n🎉 Sentiment analysis model training completed successfully!")
