"""Polite breadth-first crawler: respects robots.txt, stays on one domain, limited page count."""
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from urllib import robotparser
from urllib.parse import urldefrag, urljoin, urlparse

import requests
from bs4 import BeautifulSoup

HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; SEOAuditPro/1.0; student project)"}
SKIP_EXT = (".jpg", ".jpeg", ".png", ".gif", ".svg", ".webp", ".avif", ".pdf", ".zip", ".css",
            ".js", ".ico", ".mp4", ".mp3", ".xml", ".woff", ".woff2", ".docx", ".xlsx")


def normalize(url: str) -> str:
    url = url.strip()
    if not url.startswith(("http://", "https://")):
        url = "https://" + url
    return urldefrag(url)[0]


def _key(url: str) -> str:
    return url.rstrip("/").lower()


def _exists(url: str, timeout: int = 8) -> bool:
    try:
        r = requests.get(url, headers=HEADERS, timeout=timeout)
        return r.status_code == 200 and len(r.content) > 0
    except requests.RequestException:
        return False


def _robots(base: str):
    rp = robotparser.RobotFileParser()
    try:
        r = requests.get(urljoin(base, "/robots.txt"), headers=HEADERS, timeout=8)
        if r.status_code == 200:
            rp.parse(r.text.splitlines())
            return rp, True
    except requests.RequestException:
        pass
    return None, False


def fetch_page(url: str, timeout: int = 12) -> dict:
    start = time.time()
    resp = requests.get(url, headers=HEADERS, timeout=timeout)
    elapsed = time.time() - start
    return {
        "url": resp.url,
        "status": resp.status_code,
        "elapsed": elapsed,
        "size_kb": len(resp.content) / 1024,
        "html": resp.text if "html" in resp.headers.get("Content-Type", "").lower() else "",
        "redirected": bool(resp.history),
    }


def crawl(start_url: str, max_pages: int = 15, progress=None):
    """Return (pages, site_info). Each page is a dict with html, status, timing and its links."""
    start_url = normalize(start_url)
    parsed = urlparse(start_url)
    base = f"{parsed.scheme}://{parsed.netloc}"
    rp, robots_exists = _robots(base)
    sitemap_exists = _exists(urljoin(base, "/sitemap.xml")) or _exists(urljoin(base, "/sitemap_index.xml"))

    queue, seen, pages = deque([(start_url, 0)]), {_key(start_url)}, []
    while queue and len(pages) < max_pages:
        url, depth = queue.popleft()
        if rp and not rp.can_fetch(HEADERS["User-Agent"], url):
            continue
        try:
            page = fetch_page(url)
        except requests.RequestException:
            continue
        if not page["html"]:
            continue
        page["depth"] = depth
        soup = BeautifulSoup(page["html"], "html.parser")
        internal, external = [], []
        for a in soup.find_all("a", href=True):
            link = urldefrag(urljoin(page["url"], a["href"].strip()))[0]
            p = urlparse(link)
            if p.scheme not in ("http", "https"):
                continue
            (internal if p.netloc == parsed.netloc else external).append(link)
        page["internal_links"], page["external_links"] = internal, external
        pages.append(page)
        if progress:
            progress(len(pages), max_pages, page["url"])
        if page["status"] == 200:
            for link in internal:
                if _key(link) not in seen and not urlparse(link).path.lower().endswith(SKIP_EXT):
                    seen.add(_key(link))
                    queue.append((link, depth + 1))
        time.sleep(0.15)  # be polite to the server
    return pages, {"robots_exists": robots_exists, "sitemap_exists": sitemap_exists}


def _check(link: str):
    try:
        r = requests.head(link, headers=HEADERS, timeout=8, allow_redirects=True)
        if r.status_code in (403, 405, 501):
            r = requests.get(link, headers=HEADERS, timeout=8, stream=True)
        return link, r.status_code
    except requests.RequestException:
        return link, 0


def find_broken_links(pages: list, limit: int = 60):
    """HEAD-check unique links (multi-threaded). Returns list of {url, status, source}."""
    source = {}
    for p in pages:
        for link in p["internal_links"] + p["external_links"]:
            source.setdefault(link, p["url"])
    targets = list(source)[:limit]
    with ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(_check, targets))
    return [{"url": u, "status": s, "source": source[u]} for u, s in results if s == 0 or s >= 400]
