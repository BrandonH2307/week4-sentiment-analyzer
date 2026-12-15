
import nltk
import string

from nltk.corpus import movie_reviews, stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Download NLTK resources
nltk.download("movie_reviews")
nltk.download("punkt")
nltk.download("punkt_tab")
nltk.download("stopwords")
nltk.download("wordnet")
nltk.download("omw-1.4")

# Prepare preprocessing tools
stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

# Preprocessing function
def preprocess_text(text):
    words = word_tokenize(text.lower())
    words = [word for word in words if word not in string.punctuation]
    words = [word for word in words if word not in stop_words]
    words = [lemmatizer.lemmatize(word) for word in words]
    return " ".join(words)

# Load movie reviews
reviews = []
labels = []

for category in movie_reviews.categories():
    for fileid in movie_reviews.fileids(category):
        reviews.append(preprocess_text(movie_reviews.raw(fileid)))
        labels.append(category)

# Count examples in each class
print("Positive reviews:", labels.count("pos"))
print("Negative reviews:", labels.count("neg"))

# Split training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    reviews,
    labels,
    test_size=0.2,
    random_state=42,
    stratify=labels
)

print("Training examples:", len(X_train))
print("Testing examples:", len(X_test))

# Convert text into numerical features
vectorizer = TfidfVectorizer()
X_train_vectors = vectorizer.fit_transform(X_train)
X_test_vectors = vectorizer.transform(X_test)

# Train classifier
model = MultinomialNB()
model.fit(X_train_vectors, y_train)

# Evaluate model
predictions = model.predict(X_test_vectors)

accuracy = accuracy_score(y_test, predictions)

print("\nAccuracy:", round(accuracy * 100, 2), "%")
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions, labels=["neg", "pos"]))

print("\nClassification Report:")
print(classification_report(y_test, predictions))

# Save model and vectorizer for later use
import pickle

with open("sentiment_model.pkl", "wb") as file:
    pickle.dump(model, file)

with open("tfidf_vectorizer.pkl", "wb") as file:
    pickle.dump(vectorizer, file)
