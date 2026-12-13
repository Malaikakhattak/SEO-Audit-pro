# Report Guide - SEO Audit Pro

Suggested chapters for your 7th-semester report. Replace the placeholders with your own screenshots and results.

## 1. Introduction
- Company: Evoke Solutionz, digital marketing / SEO / web development services.
- Problem: SEO audits are done manually, are slow and inconsistent.
- Objective: automate the audit and add content analysis using NLP.

## 2. Literature / Background (1-2 pages)
- What on-page and technical SEO are; Google's title/meta/heading guidelines.
- TF-IDF, cosine similarity, K-Means clustering + silhouette score, Isolation Forest, PageRank, Flesch Reading Ease (cite a textbook or paper for each; PageRank: Brin & Page 1998, Isolation Forest: Liu et al. 2008).
- Existing tools (Screaming Frog, Ahrefs Site Audit, Lighthouse) and how yours differs: free, open-source, adds NLP topic view.

## 3. System Design
- Architecture: UI -> pipeline -> crawler / analyzer / NLP -> SQLite -> report (draw a block diagram).
- Data flow of one audit run.
- Scoring formula: page = 100 - sum(penalties); site = mean(page) - site penalties (include the penalty table from `seo/analyzer.py`).

## 4. Implementation
- Tools: Python, requests, BeautifulSoup, scikit-learn, pandas, Plotly, Streamlit, SQLite.
- Crawler (BFS, robots.txt, politeness), analyzer rules, NLP modules.
- Algorithms: TF-IDF weight = tf x idf; cosine similarity for duplicates (threshold 0.9); K-Means on TF-IDF vectors with k chosen by best silhouette score (2..6); SVD for the 2-D plot.
- Link graph: directed graph of internal links, PageRank PR(p) = (1-d)/N + d * sum(PR(q)/out(q)) with d = 0.85, click depth by BFS shortest path from the homepage.
- Anomaly detection: standardize 9 page features (StandardScaler), Isolation Forest (200 trees, contamination 0.12); the reason is the feature with the largest |z-score|.
- Suggestions: meta description = sentence maximizing (sum of TF-IDF weights) x position bonus, trimmed to 155 chars; title = H1 + brand, trimmed to 60.
- Content gap: terms in the competitor's top-40 TF-IDF keywords that are missing from yours; overlap = Jaccard index.

## 5. Testing and Results
- Unit tests (11 pytest cases covering analyzer, NLP, graph, outliers, suggestions, comparison, database) and a local test site with known defects (missing H1, broken link, duplicate pages).
- Run it on the company website and on 2-3 other sites; show screenshots of each dashboard tab and a score comparison table.
- Show the History tab: score before vs after fixes.

## 6. Limitations and Future Work
Be explicit about these (your report should state them, not hide them):
- Scoring is rule-based with hand-chosen penalty weights, not learned from search-ranking data; weights are a design decision and should be justified or tuned.
- The ML is unsupervised (TF-IDF, K-Means, Isolation Forest, cosine similarity), so there is no accuracy figure; evaluate clusters with the silhouette score and by manual inspection.
- Static HTML only: JavaScript-rendered content is not analysed.
- Anomaly detection is only meaningful with 8+ pages; clustering with 3+.
- Auto-generated titles/descriptions are drafts and need human review.

Future work:
- No JavaScript rendering (add Playwright), no Core Web Vitals (add PageSpeed API).
- Replace rule-based scoring with a supervised model if ranking data becomes available.
- Add PDF export, scheduled audits, multi-user login.

## 7. Conclusion
