"""Side-by-side comparison of two audits plus TF-IDF based content-gap analysis."""
import pandas as pd


def _row(res):
    p, iss = res["pages_df"], res["issues_df"]
    p = p[p["status"] == 200]
    sev = iss["severity"].value_counts()
    return {
        "SEO score": res["score"], "Pages crawled": len(res["pages_df"]),
        "Critical issues": int(sev.get("Critical", 0)), "Warnings": int(sev.get("Warning", 0)),
        "Avg words per page": round(p["words"].mean(), 0) if len(p) else 0,
        "Avg response time (s)": round(p["response_s"].mean(), 2) if len(p) else 0,
        "% pages with meta description": round(100 * (p["meta_desc_len"] > 0).mean(), 0) if len(p) else 0,
        "% pages with structured data": round(100 * p["has_schema"].mean(), 0) if len(p) else 0,
        "Avg readability (Flesch)": res["avg_readability"] if res["avg_readability"] is not None else float("nan"),
        "Broken links": len(res["broken"]),
        "Avg internal links per page": round(p["internal_links"].mean(), 1) if len(p) else 0,
    }


HIGHER_IS_BETTER = {"SEO score": True, "Critical issues": False, "Warnings": False, "Avg words per page": True,
                    "Avg response time (s)": False, "% pages with meta description": True,
                    "% pages with structured data": True, "Avg readability (Flesch)": True,
                    "Broken links": False, "Avg internal links per page": True}


def compare(a: dict, b: dict):
    """Return (table, gap_terms_for_a, overlap). Gap terms appear in site B's top keywords but not in A's."""
    ra, rb = _row(a), _row(b)
    rows = []
    for k in ra:
        va, vb = ra[k], rb[k]
        better = ""
        if k in HIGHER_IS_BETTER and va == va and vb == vb and va != vb:
            better = "You" if (va > vb) == HIGHER_IS_BETTER[k] else "Competitor"
        elif k in HIGHER_IS_BETTER and va == vb:
            better = "Tie"
        rows.append({"Metric": k, "Your site": va, "Competitor": vb, "Better": better})
    ta = {t for t, _ in a["keywords_wide"]}
    tb = [t for t, _ in b["keywords_wide"]]
    gap = [t for t in tb if t not in ta][:15]
    union = ta | set(tb)
    overlap = round(100 * len(ta & set(tb)) / len(union), 1) if union else 0.0
    return pd.DataFrame(rows), gap, overlap
