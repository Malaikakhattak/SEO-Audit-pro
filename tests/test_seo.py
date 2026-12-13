import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from seo import analyzer, database, nlp

GOOD = """<html lang='en'><head><title>Digital Marketing Agency in Brisbane | Evoke</title>
<meta name='description' content='We help Brisbane businesses grow with SEO, PPC and social media marketing that delivers real leads.'>
<meta name='viewport' content='width=device-width'><link rel='canonical' href='/'></head>
<body><h1>Digital Marketing</h1><h2>SEO</h2><img src='a.jpg' alt='team'><p>%s</p></body></html>""" % ("Marketing helps businesses grow online. " * 60)


def page(html, **kw):
    d = {"url": "https://x.com/", "html": html, "status": 200, "elapsed": 0.5, "size_kb": 50, "depth": 0,
         "internal_links": ["https://x.com/a"] * 3, "external_links": []}
    d.update(kw)
    return d


def test_good_page_scores_high():
    m, issues = analyzer.analyze_page(page(GOOD))
    assert m["score"] >= 85 and m["h1_count"] == 1


def test_missing_title_and_meta_are_critical():
    m, issues = analyzer.analyze_page(page("<html><body><p>hi</p></body></html>"))
    msgs = [i["issue"] for i in issues if i["severity"] == "Critical"]
    assert "Missing title tag" in msgs and "Missing meta description" in msgs
    assert m["score"] < 50


def test_flesch_and_short_text():
    assert nlp.flesch_reading_ease("Too short.") is None
    easy = "The cat sat on the mat. " * 20
    assert nlp.flesch_reading_ease(easy) > 80


def test_duplicates_detected():
    a = "seo marketing leads real estate " * 30
    b = "gardening roses tulips soil water " * 30
    d = nlp.find_duplicates([a, a, b], ["u1", "u2", "u3"])
    assert len(d) == 1 and d[0]["similarity"] > 0.99


def test_clusters_and_keywords():
    texts = ["seo marketing google ranking traffic keywords " * 6, "seo ranking google search traffic " * 6,
             "web design website html css layout " * 6, "website css html responsive design " * 6,
             "ecommerce store shop cart checkout payment " * 6]
    urls = [f"u{i}" for i in range(5)]
    df = nlp.cluster_pages(texts, urls, k=3)
    assert df is not None and df["cluster"].nunique() >= 2
    assert nlp.top_keywords(texts)[0][1] > 0


def test_database_roundtrip(tmp_path):
    p = tmp_path / "t.db"
    database.save_audit("https://x.com", 80, 5, 2, 3, path=p)
    assert database.get_history("https://x.com", path=p)[0][1] == 80


# ---------------- advanced modules ----------------
import pandas as pd
from seo import compare, graph, outliers, suggest


def test_graph_pagerank_and_depth():
    def pg(u, links):
        return {"url": u, "status": 200, "internal_links": links, "external_links": []}
    pages = [pg("https://x.com/", ["https://x.com/a", "https://x.com/b"]),
             pg("https://x.com/a", ["https://x.com/c"]), pg("https://x.com/b", ["https://x.com/c"]),
             pg("https://x.com/c", ["https://x.com/d"]), pg("https://x.com/d", [])]
    df, pos, edges = graph.analyze(pages)
    d = df.set_index("url")
    assert d.loc["https://x.com/c", "inbound"] == 2 and d.loc["https://x.com/d", "click_depth"] == 3
    assert abs(df["pagerank"].sum() - 1) < 0.01 and len(edges) == 5


def test_outlier_detected():
    rows = [{"url": f"u{i}", "status": 200, "words": 400 + i, "title_len": 45, "meta_desc_len": 120, "h2_count": 3,
             "images": 5, "internal_links": 20, "external_links": 2, "response_s": 0.5, "size_kb": 120} for i in range(12)]
    rows.append({**rows[0], "url": "weird", "words": 9000, "size_kb": 4000})
    out = outliers.find_outliers(pd.DataFrame(rows))
    assert "weird" in set(out["url"])
    assert outliers.find_outliers(pd.DataFrame(rows[:4])) is None


def test_suggestions_lengths():
    text = ("Our agency helps local businesses grow online with search engine optimization and paid advertising. "
            "We also build fast responsive websites. Contact us today.")
    d = suggest.suggest_meta_description(text)
    assert 70 <= len(d) <= 160
    t = suggest.suggest_title(["Web Design"], "https://www.evoke-solutionz.co/")
    assert "Evoke Solutionz" in t and len(t) <= 60


def test_compare_table_and_gap():
    def res(score, kws):
        pdf = pd.DataFrame([{"status": 200, "words": 500, "response_s": 1.0, "meta_desc_len": 100, "has_schema": True,
                             "internal_links": 10}])
        return {"score": score, "pages_df": pdf, "issues_df": pd.DataFrame(columns=["severity"]), "broken": [],
                "avg_readability": 50.0, "keywords_wide": [(k, 1.0) for k in kws]}
    table, gap, overlap = compare.compare(res(80, ["seo", "ppc"]), res(60, ["seo", "branding", "video"]))
    assert table.set_index("Metric").loc["SEO score", "Better"] == "You"
    assert gap == ["branding", "video"] and 0 < overlap < 100


def test_paragraph_extraction_excludes_headings():
    html = "<body><h1>Big Heading Title</h1><nav><li>Menu</li></nav><p>Real body sentence one is here.</p></body>"
    t = nlp.extract_paragraphs(html)
    assert "Heading" not in t and "Menu" not in t and "Real body" in t
