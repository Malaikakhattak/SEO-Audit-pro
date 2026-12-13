"""Internal link graph analysis: PageRank, inbound links and click depth (graph theory)."""
import networkx as nx
import pandas as pd


def _k(url: str) -> str:
    return url.rstrip("/").lower()


def analyze(pages: list):
    """Return (df, positions, edges). PageRank uses damping factor 0.85 on the internal link graph."""
    crawled = {_k(p["url"]): p["url"] for p in pages if p["status"] == 200}
    G = nx.DiGraph()
    G.add_nodes_from(crawled)
    for p in pages:
        src = _k(p["url"])
        if src not in crawled:
            continue
        for link in set(p["internal_links"]):
            dst = _k(link)
            if dst in crawled and dst != src:
                G.add_edge(src, dst)
    if len(G) == 0:
        return pd.DataFrame(columns=["url", "inbound", "outbound", "pagerank", "click_depth"]), {}, []
    pr = nx.pagerank(G, alpha=0.85) if G.number_of_edges() else {n: 1 / len(G) for n in G}
    start = _k(pages[0]["url"])
    depth = nx.single_source_shortest_path_length(G, start) if start in G else {}
    df = pd.DataFrame([{
        "url": crawled[n], "inbound": G.in_degree(n), "outbound": G.out_degree(n),
        "pagerank": round(pr[n], 4), "click_depth": depth.get(n),
    } for n in G]).sort_values("pagerank", ascending=False).reset_index(drop=True)
    pos = nx.spring_layout(G, seed=42) if len(G) > 1 else {n: (0.0, 0.0) for n in G}
    labels = {n: crawled[n] for n in G}
    edges = [(labels[a], labels[b]) for a, b in G.edges]
    pos = {labels[n]: (float(x), float(y)) for n, (x, y) in pos.items()}
    return df, pos, edges
