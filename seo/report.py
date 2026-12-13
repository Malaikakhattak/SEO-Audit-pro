"""Self-contained HTML report (open in browser -> Print -> Save as PDF)."""
from datetime import datetime
from html import escape


def _table(df) -> str:
    head = "".join(f"<th>{escape(str(c))}</th>" for c in df.columns)
    rows = "".join("<tr>" + "".join(f"<td>{escape(str(v))}</td>" for v in r) + "</tr>" for r in df.itertuples(index=False))
    return f"<table><tr>{head}</tr>{rows}</table>"


def build_html(res: dict) -> str:
    issues = res["issues_df"]
    sev = issues["severity"].value_counts() if len(issues) else {}
    cards = "".join(f"<div class='card'><b>{v}</b><span>{k}</span></div>" for k, v in
                    [("SEO score", f"{res['score']}/100 ({res['grade']})"), ("Pages crawled", len(res["pages_df"])),
                     ("Critical", int(sev.get("Critical", 0))), ("Warnings", int(sev.get("Warning", 0)))])
    kw = "".join(f"<li>{escape(k)} <small>({s})</small></li>" for k, s in res["keywords"][:10])
    broken = "".join(f"<li>{escape(b['url'])} - status {b['status']} (on {escape(b['source'])})</li>" for b in res["broken"]) or "<li>None found</li>"
    top = issues.sort_values("penalty", ascending=False).head(20)[["severity", "issue", "fix", "url"]] if len(issues) else issues
    pages = res["pages_df"][["url", "status", "score", "words", "title_len", "meta_desc_len", "response_s"]]
    sugg = res["suggestions"].head(15)
    gdf = res["graph_df"].head(8)
    return f"""<!doctype html><html><head><meta charset='utf-8'><title>SEO Audit Report</title><style>
body{{font-family:Arial,sans-serif;max-width:1000px;margin:30px auto;padding:0 16px;color:#222}}
.cards{{display:flex;gap:12px;flex-wrap:wrap}}.card{{flex:1;min-width:150px;background:#f3f6fb;padding:14px;border-radius:8px}}
.card b{{display:block;font-size:22px}}table{{border-collapse:collapse;width:100%;font-size:13px;margin:10px 0}}
th,td{{border:1px solid #ddd;padding:6px;text-align:left;word-break:break-word}}th{{background:#1f3b73;color:#fff}}</style></head><body>
<h1>SEO Audit Report</h1><p><b>Website:</b> {escape(res['url'])}<br><b>Generated:</b> {datetime.now():%Y-%m-%d %H:%M}</p>
<div class='cards'>{cards}</div>
<h2>Top issues</h2>{_table(top)}
<h2>Page-by-page results</h2>{_table(pages)}
<h2>Suggested fixes (auto-generated)</h2>{_table(sugg)}
<h2>Most important pages (internal PageRank)</h2>{_table(gdf)}
<h2>Top keywords (TF-IDF)</h2><ul>{kw}</ul>
<h2>Broken links</h2><ul>{broken}</ul>
</body></html>"""
