# SEO Audit Pro

A multi-page website SEO auditor with NLP-based content analysis, built as an internship project
for **Evoke Solutionz** (digital marketing & web development agency).

Enter a URL and the tool crawls the site, audits every page against 20+ SEO rules, scores the site,
analyses the content with NLP / unsupervised machine learning, and exports a client-ready report.

## Features
| Area | What it does |
|---|---|
| Crawler | Breadth-first, same-domain, respects robots.txt, page limit, polite delay |
| Technical SEO | HTTPS, status codes, response time, page size, robots.txt, sitemap.xml, canonical, noindex, viewport |
| On-page SEO | Title / meta description length, H1/H2 structure, thin content, image alt text, Open Graph, JSON-LD, lang |
| Broken links | Multi-threaded HEAD checks of internal and external links |
| Scoring | Transparent penalty model: page score = 100 - penalties; site score = mean page score - site penalties; grades A-F |
| NLP / ML | TF-IDF keyword & phrase extraction, Flesch readability, near-duplicate detection (cosine similarity), K-Means topic clustering (k chosen automatically by silhouette score) + SVD 2-D map |
| Keyword check | Target keyword in title, meta, H1, first 100 words, density |
| Link graph | Internal link graph (NetworkX): PageRank, inbound/outbound links, click depth, weakly linked and deep pages |
| Anomaly detection | Isolation Forest flags pages whose size, word count, links or speed differ strongly from the rest of the site, with the main reason |
| Auto fixes | Suggested titles (H1 + brand) and meta descriptions (most informative sentence by TF-IDF) |
| Competitor mode | Side-by-side metrics plus content-gap terms and keyword overlap (Jaccard) |
| History | SQLite stores every audit so progress can be tracked after fixes |
| Reports | Interactive Streamlit dashboard, CSV export, printable HTML report |

## Run
```
pip install -r requirements.txt
streamlit run app.py
```
Open http://localhost:8501, enter a URL, choose max pages, click **Run Audit**.

Run tests: `python -m pytest -q tests`

## Project structure
```
app.py              Streamlit dashboard (UI only)
seo/crawler.py      Crawling, robots.txt/sitemap detection, broken-link checker
seo/analyzer.py     Per-page rules, issues and scoring
seo/nlp.py          TF-IDF, readability, duplicates, clustering, keyword report
seo/graph.py        Link graph, PageRank, click depth
seo/outliers.py     Isolation Forest anomaly detection
seo/suggest.py      Title / meta description suggestions
seo/compare.py      Competitor comparison and content gap
seo/pipeline.py     Orchestrates a full audit and site-level scoring
seo/database.py     SQLite audit history
seo/report.py       HTML report generator
tests/test_seo.py   Unit tests (pytest)
docs/REPORT_GUIDE.md  Suggested structure for the semester report
```

## Limitations (be upfront about these)
- Static HTML only: pages rendered by JavaScript are not executed.
- Scores come from rule-based penalties, not from a model trained on search rankings.
- The ML part is unsupervised (TF-IDF, K-Means, cosine similarity), not a supervised ranking predictor.
- Suggested titles/descriptions are drafts for a human to review, not final copy.
- Anomaly detection and clustering need enough pages (8+ and 3+) to be meaningful.
- No backlink, keyword-ranking or Core Web Vitals data (these need paid APIs such as Search Console / PageSpeed).
