"""Automatic fix suggestions: extractive (TF-IDF sentence ranking) meta descriptions and rule-based titles."""
import re
from urllib.parse import urlparse

from sklearn.feature_extraction.text import TfidfVectorizer


def _cut(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit].rsplit(" ", 1)[0].rstrip(" ,;:-|") + "..."


def brand_from_url(url: str) -> str:
    host = urlparse(url).netloc.replace("www.", "").split(":")[0]
    return host.split(".")[0].replace("-", " ").title()


def suggest_meta_description(text: str, max_len: int = 155) -> str:
    """Pick the most informative sentence (sum of TF-IDF weights, with a bonus for early position)."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    cands = [(i, s) for i, s in enumerate(sentences) if 40 <= len(s) <= 300]
    if not cands:
        return ""
    try:
        X = TfidfVectorizer(stop_words="english").fit_transform([s for _, s in cands])
    except ValueError:
        return ""
    weights = X.sum(axis=1).A1
    best = max(range(len(cands)), key=lambda n: weights[n] * (1 + 0.5 / (1 + cands[n][0])))
    start = cands[best][0]
    desc, j = sentences[start], start + 1
    while len(desc) < 100 and j < len(sentences):
        desc += " " + sentences[j]
        j += 1
    return _cut(desc, max_len)


def suggest_title(h1s, url: str, current: str = "") -> str:
    base = (h1s[0] if h1s else current).strip()
    if not base:
        return ""
    if len(base) < 30:
        base = f"{base} | {brand_from_url(url)}"
    return _cut(base, 60)
