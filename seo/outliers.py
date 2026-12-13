"""Unsupervised anomaly detection (Isolation Forest) to flag pages that differ strongly from the rest of the site."""
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

FEATURES = ["words", "title_len", "meta_desc_len", "h2_count", "images",
            "internal_links", "external_links", "response_s", "size_kb"]


def find_outliers(pages_df, contamination: float = 0.12):
    """Return DataFrame(url, anomaly_score, main_reason) or None if fewer than 8 pages."""
    df = pages_df[pages_df["status"] == 200].reset_index(drop=True)
    if len(df) < 8:
        return None
    X = df[FEATURES].fillna(0).astype(float)
    Z = StandardScaler().fit_transform(X)
    iso = IsolationForest(n_estimators=200, contamination=contamination, random_state=42).fit(Z)
    flagged = iso.predict(Z) == -1
    scores = -iso.score_samples(Z)  # higher = more anomalous
    rows = []
    for i in range(len(df)):
        if flagged[i]:
            j = abs(Z[i]).argmax()
            rows.append({"url": df.loc[i, "url"], "anomaly_score": round(float(scores[i]), 3),
                         "main_reason": f"{FEATURES[j]} = {X.iloc[i, j]:g} (z = {Z[i, j]:+.1f})"})
    return pd.DataFrame(rows, columns=["url", "anomaly_score", "main_reason"]).sort_values("anomaly_score", ascending=False)
