import re
import numpy as np
import pandas as pd
import networkx as nx
from itertools import combinations
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from keybert import KeyBERT
from sentence_transformers import SentenceTransformer
from preprocess import basic_clean, preprocess_for_tfidf


# 1. TF-IDF (use previous csv corpus)
df = pd.read_csv("processed data.csv")
tfidf_corpus = df["text_clean"].dropna().astype(str)
tfidf_corpus = tfidf_corpus[tfidf_corpus.str.strip() != ""]
tfidf_vectorizer = TfidfVectorizer(
    max_features=3000,
    ngram_range=(1, 1),   # changed from (1, 2) to (1, 1)
    min_df=5,
    max_df=0.8
)
tfidf_vectorizer.fit(tfidf_corpus)
tfidf_feature_names = np.array(tfidf_vectorizer.get_feature_names_out())
def normalize_top_n(top_n: int) -> int:
    if not isinstance(top_n, int):
        return 10
    if top_n < 1:
        return 1
    if top_n > 30:
        return 30
    return top_n
def extract_tfidf_keywords(text: str, top_n: int = 10):
    top_n = normalize_top_n(top_n)
    clean_text = preprocess_for_tfidf(text)
    if not clean_text.strip():
        return []
    vector = tfidf_vectorizer.transform([clean_text])
    scores = vector.toarray().flatten()
    if scores.sum() == 0:
        return []
    top_idx = scores.argsort()[::-1][:top_n]
    results = []
    for idx in top_idx:
        if scores[idx] > 0:
            results.append({
                "keyword": str(tfidf_feature_names[idx]),
                "score": round(float(scores[idx]), 2)
            })
    return results


# 2. TextRank
textrank_stop_words = set(ENGLISH_STOP_WORDS).union({
    "just", "really", "also", "one", "get", "got"
})
def tokenize_textrank_text(text: str):
    tokens = [w.strip().lower() for w in str(text).split() if w.strip()]
    tokens = [
        w for w in tokens
        if w not in textrank_stop_words and len(w) > 2 and w.isalpha()
    ]
    return tokens
def build_cooccurrence_graph(tokens, window_size=4):
    graph = nx.Graph()
    for token in tokens:
        graph.add_node(token)
    for i in range(len(tokens)):
        window_tokens = tokens[i:i + window_size]
        for w1, w2 in combinations(window_tokens, 2):
            if w1 != w2:
                if graph.has_edge(w1, w2):
                    graph[w1][w2]["weight"] += 1
                else:
                    graph.add_edge(w1, w2, weight=1)
    return graph
def extract_textrank_keywords(text: str, top_n: int = 10, window_size: int = 4):
    top_n = normalize_top_n(top_n)
    clean_text = basic_clean(text)
    tokens = tokenize_textrank_text(clean_text)
    if len(tokens) == 0:
        return []
    if len(tokens) == 1:
        return [{"keyword": tokens[0], "score": 1.0}]
    graph = build_cooccurrence_graph(tokens, window_size)
    scores = nx.pagerank(graph, weight="weight")
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_n]
    results = []
    for kw, score in ranked:
        results.append({
            "keyword": str(kw),
            "score": round(float(score), 2)
        })
    return results


# 3. KeyBERT
sentence_model = SentenceTransformer("all-MiniLM-L6-v2")
kw_model = KeyBERT(model=sentence_model)
def phrase_exists_in_text(phrase: str, text: str) -> bool:
    """
    Keep a keyword only if it appears as a natural contiguous phrase
    in the cleaned text.
    """
    pattern = r"\b" + re.escape(phrase.lower()) + r"\b"
    return re.search(pattern, text.lower()) is not None
def extract_keybert_keywords(text: str, top_n: int = 10):
    top_n = normalize_top_n(top_n)
    clean_text = basic_clean(text)
    if not clean_text.strip():
        return []
    raw_keywords = kw_model.extract_keywords(
        clean_text,
        keyphrase_ngram_range=(1, 2),
        stop_words="english",
        top_n=top_n * 3
    )
    filtered_keywords = []
    for kw, score in raw_keywords:
        if phrase_exists_in_text(kw, clean_text):
            filtered_keywords.append({
                "keyword": str(kw),
                "score": round(float(score), 2)
            })
        if len(filtered_keywords) >= top_n:
            break
    return filtered_keywords


# 4. Return all three models
def extract_all_keywords(text: str, top_n: int = 10):
    top_n = normalize_top_n(top_n)
    return {
        "top_n": top_n,
        "tfidf": extract_tfidf_keywords(text, top_n),
        "textrank": extract_textrank_keywords(text, top_n),
        "keybert": extract_keybert_keywords(text, top_n)
    }