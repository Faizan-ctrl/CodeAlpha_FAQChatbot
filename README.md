# CodeAlpha_FAQChatbot

An NLP-powered FAQ chatbot that matches user questions to the closest known FAQ using **TF-IDF vectorization + cosine similarity**, built for the CodeAlpha AI Internship (Task 2).

The demo dataset is themed around **Convertly** (a free PDF/image conversion tool), but `faqs.json` can be swapped for any topic.

## Features
- Preprocessing pipeline: lowercasing, punctuation removal, stopword removal, and lemmatization (via NLTK)
- TF-IDF vectorization of all FAQ questions (via scikit-learn)
- Cosine similarity matching between the user's query and every known FAQ
- Confidence-threshold fallback — if no FAQ is a good enough match, the bot admits it doesn't know rather than guessing
- Simple, polished chat UI with starter-question suggestion chips
- Runnable as a standalone terminal chatbot (`chatbot.py`) or as a full web app (`app.py`)

## Setup

```bash
pip install -r requirements.txt
```

NLTK will automatically download the small `stopwords` and `wordnet` corpora on first run (requires internet once). If it can't reach the internet, the chatbot still works — it just skips stopword removal/lemmatization.

## Run — Web App

```bash
uvicorn app:app --reload
```

Then open **http://127.0.0.1:8000** in your browser.

## Run — Terminal Only

```bash
python chatbot.py
```

## Project Structure
```
CodeAlpha_FAQChatbot/
├── app.py              # FastAPI backend (API + serves frontend)
├── chatbot.py           # Core NLP matching logic (standalone-runnable)
├── faqs.json            # FAQ dataset (question/answer pairs) — swap this for your own topic
├── static/
│   └── index.html       # Chat UI
├── requirements.txt
└── README.md
```

## API Endpoints
- `POST /api/chat` — body: `{ "message": "is convertly free?" }` → returns matched answer + confidence score
- `GET /api/faqs` — returns the full FAQ list

## How it works
1. Every FAQ question is preprocessed and converted into a TF-IDF vector.
2. When a user asks something, their message goes through the same preprocessing and is vectorized the same way.
3. Cosine similarity is computed between the user's vector and every FAQ vector.
4. The FAQ with the highest similarity score is returned as the answer — unless the best score is below a confidence threshold (default `0.25`), in which case the bot asks the user to rephrase.

## Customizing
To use this for a different topic, just replace the contents of `faqs.json` with your own question/answer pairs — no code changes needed.

## Tech Stack
`Python` · `FastAPI` · `scikit-learn` (TF-IDF, cosine similarity) · `NLTK` · `HTML/CSS/JavaScript`
