"""
CodeAlpha - FAQ Chatbot
Core matching logic: preprocesses FAQ questions and matches user queries
to the closest FAQ using TF-IDF vectorization + cosine similarity.
"""

import json
import re
import string
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer

    # Ensure required NLTK data is available; download quietly if missing.
    for pkg in ["stopwords", "wordnet", "omw-1.4"]:
        try:
            nltk.data.find(f"corpora/{pkg}")
        except LookupError:
            nltk.download(pkg, quiet=True)

    STOPWORDS = set(stopwords.words("english"))
    LEMMATIZER = WordNetLemmatizer()
    NLTK_AVAILABLE = True
except Exception:
    # Fallback: run without NLTK if it's unavailable (e.g. no internet to fetch corpora).
    STOPWORDS = set()
    LEMMATIZER = None
    NLTK_AVAILABLE = False


def preprocess(text: str) -> str:
    """Lowercase, strip punctuation, remove stopwords, and lemmatize."""
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    tokens = text.split()
    if STOPWORDS:
        tokens = [t for t in tokens if t not in STOPWORDS]
    if LEMMATIZER:
        tokens = [LEMMATIZER.lemmatize(t) for t in tokens]
    return " ".join(tokens)


class FAQChatbot:
    def __init__(self, faq_path: str = None, similarity_threshold: float = 0.25):
        self.similarity_threshold = similarity_threshold
        faq_path = faq_path or Path(__file__).parent / "faqs.json"
        with open(faq_path, "r", encoding="utf-8") as f:
            self.faqs = json.load(f)

        self.questions = [item["question"] for item in self.faqs]
        self.answers = [item["answer"] for item in self.faqs]
        self.processed_questions = [preprocess(q) for q in self.questions]

        self.vectorizer = TfidfVectorizer()
        self.question_vectors = self.vectorizer.fit_transform(self.processed_questions)

    def get_response(self, user_query: str) -> dict:
        cleaned = preprocess(user_query)
        if not cleaned.strip():
            return {
                "answer": "Could you rephrase your question? I didn't catch any keywords.",
                "matched_question": None,
                "confidence": 0.0,
            }

        query_vector = self.vectorizer.transform([cleaned])
        similarities = cosine_similarity(query_vector, self.question_vectors)[0]

        best_idx = similarities.argmax()
        best_score = float(similarities[best_idx])

        if best_score < self.similarity_threshold:
            return {
                "answer": "I'm not sure I understand. Could you rephrase, or ask about "
                          "Convertly's features, pricing, supported formats, or file limits?",
                "matched_question": None,
                "confidence": round(best_score, 3),
            }

        return {
            "answer": self.answers[best_idx],
            "matched_question": self.questions[best_idx],
            "confidence": round(best_score, 3),
        }


if __name__ == "__main__":
    bot = FAQChatbot()
    print("FAQ Chatbot ready. Type 'quit' to exit.\n")
    while True:
        query = input("You: ")
        if query.strip().lower() in {"quit", "exit"}:
            break
        result = bot.get_response(query)
        print(f"Bot: {result['answer']}  (confidence: {result['confidence']})\n")
