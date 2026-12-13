"""SEO Audit Pro - Streamlit dashboard.  Run: streamlit run app.py"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from seo import compare as cmp
from seo import database, pipeline, report

st.set_page_config(page_title="SEO Audit Pro", page_icon="🔍", layout="wide")
st.title("🔍 SEO Audit Pro")
st.caption("Crawler + technical SEO audit + NLP/ML content analysis + link-graph analysis + competitor comparison.")

with st.sidebar:
    st.header("Settings")
    url = st.text_input("Website URL", "https://evokesolutionz.co/")
    competitor = st.text_input("Competitor URL (optional)", placeholder="https://competitor.com")
    max_pages = st.slider("Max pages to crawl", 3, 40, 12)
    keyword = st.text_input("Target keyword (optional)", placeholder="e.g. digital marketing")
    check_links = st.checkbox("Check for broken links", True)
    run = st.button("Run Audit", type="primary", width="stretch")


def audit(target, label):
    bar = st.progress(0.0, text=f"{label}: starting crawl...")
    try:
        return pipeline.run_audit(
            target, max_pages, keyword, check_links,
            progress=lambda i, n, u: bar.progress(i / n, text=f"{label}: crawled {i}/{n} - {u[:60]}"))
    finally:
        bar.empty()


if run:
    st.session_state.pop("cmp", None)
    try:
        res = audit(url, "Your site")
        sev = res["issues_df"]["severity"].value_counts()
        database.save_audit(res["url"], res["score"], len(res["pages_df"]),
                            int(sev.get("Critical", 0)), int(sev.get("Warning", 0)))
        st.session_state["res"] = res
        if competitor.strip():
            st.session_state["cmp"] = audit(competitor, "Competitor")
    except Exception as e:
        st.session_state.pop("res", None)
        st.error(f"Audit failed: {e}")

res = st.session_state.get("res")
if not res:
    st.info("Enter a URL in the sidebar and click **Run Audit**.")
    st.stop()

issues, pages = res["issues_df"], res["pages_df"]
sev = issues["severity"].value_counts()
c = st.columns(5)
c[0].metric("SEO Score", f"{res['score']}/100", f"Grade {res['grade']}", delta_color="off")
c[1].metric("Pages crawled", len(pages))
c[2].metric("Critical", int(sev.get("Critical", 0)))
c[3].metric("Warnings", int(sev.get("Warning", 0)))
c[4].metric("Avg readability", res["avg_readability"] if res["avg_readability"] is not None else "n/a")

tabs = st.tabs(["Overview", "Pages", "Issues & fixes", "Content (NLP)", "ML insights", "Link graph", "Compare", "History"])

with tabs[0]:
    a, b = st.columns(2)
    with a:
        fig = px.bar(pages.sort_values("score"), x="score", y="url", orientation="h", range_x=[0, 100],
                     title="Score per page", color="score", color_continuous_scale="RdYlGn")
        fig.update_layout(yaxis_title=None, height=max(300, 28 * len(pages)))
        st.plotly_chart(fig, width="stretch")
    with b:
        if len(issues):
            by_sev = issues["severity"].value_counts().reset_index()
            by_sev.columns = ["severity", "count"]
            fig = px.pie(by_sev, names="severity", values="count", title="Issues by severity", hole=0.45,
                         color="severity", color_discrete_map={"Critical": "#d62728", "Warning": "#ff7f0e", "Info": "#1f77b4"})
            st.plotly_chart(fig, width="stretch")
    s = res["site_info"]
    st.write(f"**robots.txt:** {'✅ found' if s['robots_exists'] else '❌ missing'}  |  "
             f"**sitemap.xml:** {'✅ found' if s['sitemap_exists'] else '❌ missing'}  |  "
             f"**Broken links:** {len(res['broken'])}  |  **Duplicate page pairs:** {len(res['duplicates'])}")
    st.download_button("⬇ Download HTML report", report.build_html(res), "seo_report.html", "text/html")

with tabs[1]:
    st.dataframe(pages, width="stretch", hide_index=True)
    st.download_button("⬇ Pages CSV", pages.to_csv(index=False), "pages.csv", "text/csv")

with tabs[2]:
    if issues.empty:
        st.success("No issues found.")
    else:
        pick = st.multiselect("Severity", ["Critical", "Warning", "Info"], default=["Critical", "Warning"])
        view = issues[issues["severity"].isin(pick)].sort_values("penalty", ascending=False)
        st.dataframe(view, width="stretch", hide_index=True)
    if res["broken"]:
        st.subheader("Broken links")
        st.dataframe(pd.DataFrame(res["broken"]), width="stretch", hide_index=True)
    if res["duplicates"]:
        st.subheader("Near-duplicate pages (TF-IDF cosine similarity)")
        st.dataframe(pd.DataFrame(res["duplicates"]), width="stretch", hide_index=True)
    st.subheader("Auto-generated fix suggestions")
    if res["suggestions"].empty:
        st.success("No title or meta-description rewrites needed.")
    else:
        st.caption("Titles come from the H1 plus brand name; meta descriptions are the most informative sentence "
                   "(extractive TF-IDF ranking). Review before using.")
        st.dataframe(res["suggestions"], width="stretch", hide_index=True)

with tabs[3]:
    if res["keywords"]:
        kdf = pd.DataFrame(res["keywords"], columns=["keyword", "tfidf_weight"])
        fig = px.bar(kdf.sort_values("tfidf_weight"), x="tfidf_weight", y="keyword", orientation="h",
                     title="Top keywords and phrases across the site (TF-IDF)")
        st.plotly_chart(fig, width="stretch")
    else:
        st.info("Not enough text to extract keywords.")
    if res["keyword_checks"]:
        st.subheader(f"Target keyword check: “{keyword}”")
        kc = pd.DataFrame(res["keyword_checks"]).T.reset_index().rename(columns={"index": "url"})
        st.dataframe(kc, width="stretch", hide_index=True)
    rd = pages.dropna(subset=["readability"])
    if len(rd):
        st.plotly_chart(px.histogram(rd, x="readability", nbins=10,
                                     title="Flesch reading-ease distribution (higher = easier)"), width="stretch")

with tabs[4]:
    st.subheader("Topic clusters (K-Means on TF-IDF)")
    cl = res["clusters"]
    if cl is None:
        st.info("Need at least 3 pages with enough text to cluster.")
    else:
        st.caption(f"Best k = {cl.attrs.get('k')} chosen by silhouette score ({cl.attrs.get('silhouette')}; "
                   "closer to 1 = better separated). Projected to 2-D with SVD.")
        fig = px.scatter(cl, x="x", y="y", color="cluster", hover_name="url")
        fig.update_traces(marker=dict(size=13))
        st.plotly_chart(fig, width="stretch")
        st.dataframe(cl[["url", "cluster"]], width="stretch", hide_index=True)
    st.subheader("Anomalous pages (Isolation Forest)")
    out = res["outliers"]
    if out is None:
        st.info("Needs at least 8 crawled pages.")
    elif out.empty:
        st.success("No page stands out strongly from the rest of the site.")
    else:
        st.caption("Pages whose size, word count, links or speed differ most from the site's typical page.")
        st.dataframe(out, width="stretch", hide_index=True)

with tabs[5]:
    g = res["graph_df"]
    if g.empty:
        st.info("No link graph available.")
    else:
        st.caption("Internal links as a directed graph. Node size = PageRank (damping 0.85): pages that receive "
                   "more links from important pages rank higher. Click depth = shortest path from the start page.")
        pos, edges = res["graph_pos"], res["graph_edges"]
        ex, ey = [], []
        for a_, b_ in edges:
            ex += [pos[a_][0], pos[b_][0], None]
            ey += [pos[a_][1], pos[b_][1], None]
        pr = g.set_index("url")["pagerank"]
        fig = go.Figure([
            go.Scatter(x=ex, y=ey, mode="lines", line=dict(width=0.6, color="#aaa"), hoverinfo="none"),
            go.Scatter(x=[pos[u][0] for u in pr.index], y=[pos[u][1] for u in pr.index], mode="markers+text",
                       text=[u.rstrip("/").rsplit("/", 1)[-1] or "home" for u in pr.index], textposition="top center",
                       marker=dict(size=[12 + 400 * v for v in pr.values], color=pr.values, colorscale="Viridis"),
                       hovertext=[f"{u}<br>PageRank {v}" for u, v in pr.items()], hoverinfo="text")])
        fig.update_layout(showlegend=False, xaxis=dict(visible=False), yaxis=dict(visible=False), height=520)
        st.plotly_chart(fig, width="stretch")
        st.dataframe(g, width="stretch", hide_index=True)

with tabs[6]:
    other = st.session_state.get("cmp")
    if not other:
        st.info("Enter a competitor URL in the sidebar and run the audit to compare.")
    else:
        table, gap, overlap = cmp.compare(res, other)
        st.write(f"**You:** {res['url']}  vs  **Competitor:** {other['url']}")
        st.dataframe(table, width="stretch", hide_index=True)
        st.metric("Keyword overlap (Jaccard, top-40 terms)", f"{overlap}%")
        st.subheader("Content gap")
        st.caption("Terms among the competitor's top keywords that your site does not rank in its own top 40.")
        st.write(", ".join(gap) if gap else "No clear gaps found.")

with tabs[7]:
    hdf = pd.DataFrame(database.get_history(res["url"]), columns=["when", "score", "pages", "critical", "warnings"])
    if len(hdf) < 2:
        st.info("Run the audit again later (after fixes) to see your progress here.")
    else:
        st.plotly_chart(px.line(hdf, x="when", y="score", markers=True, title="Score over time"), width="stretch")
    st.dataframe(hdf, width="stretch", hide_index=True)
