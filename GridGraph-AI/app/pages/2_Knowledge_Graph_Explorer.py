import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _common
import streamlit as st, pandas as pd, plotly.graph_objects as go, networkx as nx
from _common import guard, results
from gridgraph.knowledge_graph import queries as Q
st.title("🕸️ Knowledge Graph Explorer"); svc, g = guard(need_kg=True)
ks = results("kg_statistics.json")
if ks:
    c = st.columns(4); c[0].metric("Triples", f"{ks['total_triples']:,}"); c[1].metric("Entities", f"{ks['n_entities']:,}"); c[2].metric("SHACL conforms", str(ks["shacl"]["conforms"])); c[3].metric("Build time", f"{ks['construction_seconds']:.1f}s")
tab1, tab2, tab3 = st.tabs(["Predefined SPARQL queries", "Custom SPARQL", "Substructure"])
with tab1:
    name = st.selectbox("Query", list(Q.QUERIES)); spec = Q.QUERIES[name]; st.write(spec["desc"]); params = {k: st.number_input(k, value=int(v), step=1) for k, v in spec["params"].items()}
    if st.button("Run", key="run1"):
        r = Q.run(g, name, **{k: int(v) for k, v in params.items()}); st.caption(f"{len(r['rows'])} rows in {1000*r['seconds']:.1f} ms"); st.dataframe(pd.DataFrame(r["rows"], columns=r["vars"])); st.code(r["query"], "sparql")
with tab2:
    q = st.text_area("SPARQL (prefixes gg:, id: preloaded)", "SELECT ?s ?name WHERE { ?s a gg:Substation ; gg:name ?name } LIMIT 5")
    if st.button("Run", key="run2"):
        try: r = Q.run_raw(g, q); st.dataframe(pd.DataFrame(r["rows"], columns=r["vars"])); st.caption(f"{1000*r['seconds']:.1f} ms")
        except Exception as e: st.error(f"Query failed: {e}")
with tab3:
    sid = st.number_input("Substation", 0, 117, 7); hops = st.slider("hops", 1, 3, 2)
    r = Q.run_raw(g, "SELECT ?a ?b WHERE { ?a gg:adjacentTo ?b }"); G = nx.Graph([(int(a.rsplit('/', 1)[1]), int(b.rsplit('/', 1)[1])) for a, b in r["rows"]])
    H = G.subgraph(nx.single_source_shortest_path_length(G, int(sid), cutoff=hops)); pos = nx.spring_layout(H, seed=1)
    fig = go.Figure([go.Scatter(x=[pos[a][0], pos[b][0], None], y=[pos[a][1], pos[b][1], None], mode="lines", line=dict(color="#aaa"), hoverinfo="none", showlegend=False) for a, b in H.edges()])
    fig.add_trace(go.Scatter(x=[pos[n][0] for n in H], y=[pos[n][1] for n in H], mode="markers+text", text=[str(n) for n in H], textposition="top center", marker=dict(size=14, color=["#d62728" if n == sid else "#1f77b4" for n in H])))
    fig.update_layout(height=500, showlegend=False, xaxis=dict(visible=False), yaxis=dict(visible=False)); st.plotly_chart(fig, use_container_width=True)
    st.caption("Substation adjacency (gg:adjacentTo) extracted from the KG with SPARQL.")
