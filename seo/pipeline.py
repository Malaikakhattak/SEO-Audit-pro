"""Ties crawler + analyzer + NLP/ML + graph analysis together into one audit run."""
from statistics import mean

import pandas as pd

from . import analyzer, crawler, graph, nlp, outliers, suggest


def _suggestions(metrics):
    out = []
    for m in metrics:
        if m["status"] != 200:
            continue
        if not m["title"] or not 30 <= m["title_len"] <= 60:
            s = suggest.suggest_title(m["_h1s"], m["url"], m["title"])
            if s and s != m["title"]:
                out.append({"url": m["url"], "field": "title", "current": m["title"] or "(missing)", "suggested": s})
        if not 70 <= m["meta_desc_len"] <= 160:
            s = suggest.suggest_meta_description(m["_body"])
            if s:
                out.append({"url": m["url"], "field": "meta description", "current": m["_desc"] or "(missing)", "suggested": s})
    return pd.DataFrame(out, columns=["url", "field", "current", "suggested"])


def run_audit(url: str, max_pages: int = 15, keyword: str = "", check_links: bool = True, progress=None) -> dict:
    url = crawler.normalize(url)
    pages, site_info = crawler.crawl(url, max_pages, progress)
    if not pages:
        raise RuntimeError("No HTML pages could be fetched. Check the URL or robots.txt rules.")

    metrics, issues = [], []
    for p in pages:
        m, iss = analyzer.analyze_page(p, keyword)
        metrics.append(m)
        issues.extend(iss)
    ok = [m for m in metrics if m["status"] == 200]  # error pages would pollute the NLP results
    texts = [m["_text"] for m in ok]
    urls = [m["url"] for m in ok]
    pages_df = pd.DataFrame([{k: v for k, v in m.items() if not k.startswith("_") and k != "keyword"} for m in metrics])

    duplicates = nlp.find_duplicates(texts, urls)
    broken = crawler.find_broken_links(pages) if check_links else []
    graph_df, positions, edges = graph.analyze(pages)

    site_issues, site_penalty = [], 0

    def site_issue(sev, msg, fix, pts):
        nonlocal site_penalty
        site_penalty += pts
        site_issues.append({"url": "(site-wide)", "severity": sev, "issue": msg, "fix": fix, "penalty": pts})

    if not site_info["robots_exists"]:
        site_issue("Info", "No robots.txt found", "Add /robots.txt to guide crawlers.", 3)
    if not site_info["sitemap_exists"]:
        site_issue("Warning", "No sitemap.xml found", "Create and submit an XML sitemap in Search Console.", 5)
    if broken:
        site_issue("Critical", f"{len(broken)} broken link(s) found", "Fix or remove the broken links listed in the Issues tab.",
                   min(15, 3 * len(broken)))
    if duplicates:
        site_issue("Warning", f"{len(duplicates)} near-duplicate page pair(s)", "Rewrite, merge or canonicalize similar pages.",
                   min(12, 4 * len(duplicates)))
    if len(graph_df) >= 5:
        deep = graph_df[graph_df["click_depth"].fillna(0) >= 4]
        if len(deep):
            site_issue("Warning", f"{len(deep)} page(s) are 4+ clicks from the homepage",
                       "Link important pages from the homepage or main menu: " + ", ".join(deep["url"].head(3)),
                       min(6, 2 * len(deep)))
        weak = graph_df[(graph_df["inbound"] <= 1) & (graph_df["click_depth"].fillna(1) > 0)]
        if len(weak):
            site_issue("Info", f"{len(weak)} page(s) have at most one internal link pointing to them",
                       "Add contextual internal links to: " + ", ".join(weak["url"].head(3)), min(3, len(weak)))

    all_issues = issues + site_issues
    score = max(0, round(mean(m["score"] for m in metrics) - site_penalty))
    readab = [m["readability"] for m in ok if m["readability"] is not None]

    return {
        "url": url, "score": score, "grade": analyzer.grade(score), "pages_df": pages_df,
        "issues_df": pd.DataFrame(all_issues, columns=["url", "severity", "issue", "fix", "penalty"]),
        "site_info": site_info, "broken": broken, "duplicates": duplicates,
        "keywords": nlp.top_keywords(texts), "keywords_wide": nlp.top_keywords(texts, 40),
        "clusters": nlp.cluster_pages(texts, urls),
        "outliers": outliers.find_outliers(pages_df),
        "graph_df": graph_df, "graph_pos": positions, "graph_edges": edges,
        "suggestions": _suggestions(metrics),
        "keyword_checks": {m["url"]: m["keyword"] for m in metrics if "keyword" in m},
        "avg_readability": round(mean(readab), 1) if readab else None,
    }
