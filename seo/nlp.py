"""NLP / unsupervised-ML helpers: readability, TF-IDF keywords, duplicate detection, topic clustering."""
import re

import numpy as np
import pandas as pd
from bs4 import BeautifulSoup
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import cosine_similarity

TOKEN = r"(?u)\b[a-zA-Z][a-zA-Z]+\b"


def extract_text(html: str) -> str:
    """Visible main-content text (navigation, footer, scripts and styles removed)."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "svg", "nav", "footer", "form"]):
        tag.decompose()
    return re.sub(r"\s+", " ", soup.get_text(" ", strip=True))


def extract_paragraphs(html: str) -> str:
    """Text from <p> and <li> elements only (no headings/menus) - used for meta-description suggestions."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "nav", "footer", "form"]):
        tag.decompose()
    parts = [t.get_text(" ", strip=True) for t in soup.find_all(["p", "li"])]
    return re.sub(r"\s+", " ", " ".join(x for x in parts if x))


def _syllables(word: str) -> int:
    word = word.lower()
    groups = re.findall(r"[aeiouy]+", word)
    count = len(groups)
    if word.endswith("e") and count > 1:
        count -= 1
    return max(1, count)


def flesch_reading_ease(text: str):
    """Flesch Reading Ease: 90+ very easy ... 0-30 very hard. None if text is too short."""
    words = re.findall(r"[A-Za-z']+", text)
    sentences = [s for s in re.split(r"[.!?]+", text) if s.strip()]
    if len(words) < 30 or not sentences:
        return None
    syl = sum(_syllables(w) for w in words)
    score = 206.835 - 1.015 * (len(words) / len(sentences)) - 84.6 * (syl / len(words))
    return round(max(0.0, min(100.0, score)), 1)


def _vectorizer(**kw):
    return TfidfVectorizer(stop_words="english", token_pattern=TOKEN, **kw)


def top_keywords(texts, top_n: int = 15):
    """Site-wide keywords/phrases ranked by summed TF-IDF weight."""
    texts = [t for t in texts if len(t.split()) >= 5]
    if not texts:
        return []
    try:
        vec = _vectorizer(ngram_range=(1, 2))
        X = vec.fit_transform(texts)
    except ValueError:
        return []
    scores = np.asarray(X.sum(axis=0)).ravel()
    terms = vec.get_feature_names_out()
    return [(terms[i], round(float(scores[i]), 3)) for i in scores.argsort()[::-1][:top_n]]


def find_duplicates(texts, urls, threshold: float = 0.9):
    """Pairs of pages whose TF-IDF cosine similarity >= threshold (possible duplicate content)."""
    idx = [i for i, t in enumerate(texts) if len(t.split()) >= 50]
    if len(idx) < 2:
        return []
    try:
        X = _vectorizer().fit_transform([texts[i] for i in idx])
    except ValueError:
        return []
    sim = cosine_similarity(X)
    pairs = []
    for a in range(len(idx)):
        for b in range(a + 1, len(idx)):
            if sim[a, b] >= threshold:
                pairs.append({"page_a": urls[idx[a]], "page_b": urls[idx[b]], "similarity": round(float(sim[a, b]), 3)})
    return sorted(pairs, key=lambda d: -d["similarity"])


def cluster_pages(texts, urls, k=None, max_k: int = 6):
    """Group pages into topics with K-Means on TF-IDF vectors.

    If k is None the best k in 2..max_k is chosen by silhouette score. A 2-D SVD projection is added for plotting.
    The chosen k and silhouette score are stored in df.attrs.
    """
    idx = [i for i, t in enumerate(texts) if len(t.split()) >= 20]
    if len(idx) < 3:
        return None
    try:
        vec = _vectorizer(max_features=500)
        X = vec.fit_transform([texts[i] for i in idx])
        n = X.shape[0]
        candidates = [k] if k else list(range(2, min(max_k, n - 1) + 1))
        best = None
        for kk in candidates:
            kk = max(2, min(kk, n - 1))
            km = KMeans(n_clusters=kk, n_init=10, random_state=42).fit(X)
            sil = silhouette_score(X, km.labels_) if len(set(km.labels_)) > 1 else -1.0
            if best is None or sil > best[0]:
                best = (sil, kk, km)
        sil, k, km = best
        xy = TruncatedSVD(n_components=2, random_state=42).fit_transform(X)
    except ValueError:
        return None
    terms = vec.get_feature_names_out()
    labels = {c: ", ".join(terms[j] for j in km.cluster_centers_[c].argsort()[::-1][:3]) for c in range(k)}
    df = pd.DataFrame({
        "url": [urls[i] for i in idx],
        "cluster": [f"Topic {c + 1}: {labels[c]}" for c in km.labels_],
        "x": xy[:, 0], "y": xy[:, 1],
    })
    df.attrs["silhouette"] = round(float(sil), 3)
    df.attrs["k"] = int(k)
    return df


def keyword_report(keyword: str, title: str, desc: str, h1s, text: str) -> dict:
    kw = keyword.strip().lower()
    words = re.findall(r"\w+", text.lower())
    count = len(re.findall(re.escape(kw), text.lower())) if kw else 0
    return {
        "in_title": kw in title.lower(),
        "in_meta_description": kw in desc.lower(),
        "in_h1": any(kw in h.lower() for h in h1s),
        "in_first_100_words": kw in " ".join(words[:100]),
        "occurrences": count,
        "density_percent": round(100 * count * max(1, len(kw.split())) / max(1, len(words)), 2),
    }
