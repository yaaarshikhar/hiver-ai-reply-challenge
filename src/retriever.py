"""
retriever.py

Lightweight retrieval over the training set using TF-IDF + cosine similarity.
Used two places:
  1) generator.py -- to find the k most similar past emails to ground the
     LLM's suggested reply (RAG / few-shot).
  2) evaluator.py -- as a cheap, dependency-light semantic-similarity proxy
     between a generated reply and the reference reply.

Why TF-IDF instead of a neural embedding model?
  - No model download needed (sandbox network is restricted to
    pypi/npm/github/anthropic -- no huggingface), so this keeps the whole
    pipeline runnable offline / anywhere without extra setup.
  - It's fast, deterministic, and good enough at this dataset's scale
    (60 short support emails) to find genuinely similar past tickets.
  - It is NOT a substitute for real semantic understanding, so the
    evaluator treats it as one signal among several (see evaluator.py),
    not the sole accuracy metric.
"""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class Retriever:
    def __init__(self, corpus):
        """corpus: list of dicts with at least 'subject', 'body', 'reply'."""
        self.corpus = corpus
        texts = [f"{c['subject']} {c['body']}" for c in corpus]
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.matrix = self.vectorizer.fit_transform(texts)

    def top_k(self, subject, body, k=3):
        query = self.vectorizer.transform([f"{subject} {body}"])
        sims = cosine_similarity(query, self.matrix)[0]
        ranked = sims.argsort()[::-1][:k]
        return [(self.corpus[i], float(sims[i])) for i in ranked]

    def similarity(self, text_a, text_b):
        """Standalone cosine similarity between two arbitrary texts,
        re-using the same fitted vocabulary for consistency."""
        vecs = self.vectorizer.transform([text_a, text_b])
        return float(cosine_similarity(vecs[0], vecs[1])[0][0])
