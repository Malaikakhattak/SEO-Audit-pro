"""Rule-based on-page analysis and a transparent penalty-based scoring model."""
import re

from bs4 import BeautifulSoup

from . import nlp


def grade(score: float) -> str:
    return "A" if score >= 90 else "B" if score >= 80 else "C" if score >= 70 else "D" if score >= 60 else "F"


def analyze_page(page: dict, keyword: str = ""):
    """Return (metrics, issues). Score = 100 - sum of penalties (never below 0)."""
    url, html = page["url"], page["html"]
    soup = BeautifulSoup(html, "html.parser")
    issues, penalty = [], 0

    def issue(sev, msg, fix, pts):
        nonlocal penalty
        penalty += pts
        issues.append({"url": url, "severity": sev, "issue": msg, "fix": fix, "penalty": pts})

    title = soup.title.get_text(strip=True) if soup.title else ""
    md = soup.find("meta", attrs={"name": re.compile("^description$", re.I)})
    desc = (md.get("content") or "").strip() if md else ""
    h1s = [h.get_text(strip=True) for h in soup.find_all("h1")]
    h2_count = len(soup.find_all("h2"))
    imgs = soup.find_all("img")
    no_alt = [i for i in imgs if not (i.get("alt") or "").strip()]
    text = nlp.extract_text(html)
    words = len(re.findall(r"\w+", text))
    flesch = nlp.flesch_reading_ease(text)
    robots = soup.find("meta", attrs={"name": re.compile("^robots$", re.I)})
    noindex = bool(robots and "noindex" in (robots.get("content") or "").lower())
    has_canonical = soup.find("link", rel="canonical") is not None
    has_viewport = soup.find("meta", attrs={"name": "viewport"}) is not None
    has_og = soup.find("meta", property="og:title") is not None
    has_schema = soup.find("script", type="application/ld+json") is not None
    has_lang = bool(soup.html and soup.html.get("lang"))

    # ---- Rules (severity, message, how to fix, penalty points) ----
    if page["status"] != 200:
        issue("Critical", f"HTTP status {page['status']}", "Fix or redirect this URL.", 30)
    if not url.startswith("https://"):
        issue("Critical", "Page not served over HTTPS", "Install an SSL certificate and redirect HTTP to HTTPS.", 10)
    if not title:
        issue("Critical", "Missing title tag", "Add a unique 30-60 character title with the main keyword.", 20)
    elif not 30 <= len(title) <= 60:
        issue("Warning", f"Title length is {len(title)} chars", "Keep titles between 30 and 60 characters.", 8)
    if not desc:
        issue("Critical", "Missing meta description", "Add a 70-160 character summary that encourages clicks.", 15)
    elif not 70 <= len(desc) <= 160:
        issue("Warning", f"Meta description length is {len(desc)} chars", "Keep it between 70 and 160 characters.", 6)
    if not h1s:
        issue("Critical", "No H1 heading", "Add one H1 describing the page topic.", 12)
    elif len(h1s) > 1:
        issue("Warning", f"{len(h1s)} H1 headings", "Use exactly one H1; use H2/H3 for sections.", 6)
    if h2_count == 0:
        issue("Info", "No H2 subheadings", "Break content into sections with H2 headings.", 2)
    if words < 150:
        issue("Critical", f"Very thin content ({words} words)", "Expand the page with useful, original content.", 12)
    elif words < 300:
        issue("Warning", f"Thin content ({words} words)", "Aim for 300+ words of useful content.", 6)
    if imgs and no_alt:
        pts = min(10, max(1, round(10 * len(no_alt) / len(imgs))))
        issue("Warning", f"{len(no_alt)} of {len(imgs)} images missing alt text", "Add descriptive alt text to every image.", pts)
    if not has_canonical:
        issue("Warning", "No canonical tag", "Add <link rel='canonical'> to avoid duplicate-URL problems.", 4)
    if noindex:
        issue("Critical", "Page is set to noindex", "Remove noindex if the page should appear in search.", 15)
    if not has_viewport:
        issue("Critical", "Missing mobile viewport tag", "Add <meta name='viewport' content='width=device-width, initial-scale=1'>.", 8)
    if not has_og:
        issue("Info", "No Open Graph tags", "Add og:title / og:description / og:image for social sharing.", 3)
    if not has_schema:
        issue("Info", "No structured data (JSON-LD)", "Add schema.org markup (Organization, LocalBusiness, FAQ...).", 3)
    if not has_lang:
        issue("Info", "Missing lang attribute on <html>", "Add lang='en' (or the right language code).", 2)
    if page["elapsed"] > 3:
        issue("Critical", f"Slow response ({page['elapsed']:.1f}s)", "Use caching, a CDN and image compression.", 10)
    elif page["elapsed"] > 1.5:
        issue("Warning", f"Response time {page['elapsed']:.1f}s", "Aim for under 1.5s server response.", 5)
    if page["size_kb"] > 1500:
        issue("Warning", f"Heavy page ({page['size_kb']:.0f} KB)", "Minify code and compress images.", 8)
    elif page["size_kb"] > 500:
        issue("Info", f"Large page ({page['size_kb']:.0f} KB)", "Consider minifying HTML/CSS/JS.", 3)
    if flesch is not None and flesch < 30:
        issue("Info", f"Hard to read (Flesch {flesch})", "Use shorter sentences and simpler words.", 3)

    metrics = {
        "url": url, "depth": page.get("depth", 0), "status": page["status"], "title": title, "title_len": len(title),
        "meta_desc_len": len(desc), "h1_count": len(h1s), "h2_count": h2_count, "words": words,
        "images": len(imgs), "images_no_alt": len(no_alt), "internal_links": len(page["internal_links"]),
        "external_links": len(page["external_links"]), "response_s": round(page["elapsed"], 2),
        "size_kb": round(page["size_kb"]), "readability": flesch, "has_schema": has_schema,
        "score": max(0, 100 - penalty), "_text": text, "_body": nlp.extract_paragraphs(html) or text, "_desc": desc, "_h1s": h1s,
    }
    if keyword.strip():
        metrics["keyword"] = nlp.keyword_report(keyword, title, desc, h1s, text)
    return metrics, issues
