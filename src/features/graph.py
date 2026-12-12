"""Heterogeneous entity graph features & community detection for fraud rings."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import community as community_louvain
import networkx as nx
import numpy as np
import pandas as pd


@dataclass
class GraphSnapshotStats:
    """Precomputed node-level graph metrics from a transaction window."""

    degree_centrality: dict[str, float] = field(default_factory=dict)
    betweenness_centrality: dict[str, float] = field(default_factory=dict)
    pagerank: dict[str, float] = field(default_factory=dict)
    triangles: dict[str, int] = field(default_factory=dict)
    community_id: dict[str, int] = field(default_factory=dict)
    community_sizes: dict[int, int] = field(default_factory=dict)
    shared_device_users: dict[str, int] = field(default_factory=dict)
    shared_card_users: dict[str, int] = field(default_factory=dict)


class EntityGraphBuilder:
    """Builds a heterogeneous (user <-> merchant <-> device <-> card) risk graph."""

    def __init__(
        self,
        pagerank_alpha: float = 0.85,
        betweenness_sample_k: int = 16,
        snapshot_window_days: int | None = 30,
        seed: int = 42,
    ) -> None:
        self.pagerank_alpha = pagerank_alpha
        self.betweenness_sample_k = betweenness_sample_k
        self.snapshot_window_days = snapshot_window_days
        self.seed = seed
        self.graph: nx.Graph = nx.Graph()
        self.stats: GraphSnapshotStats = GraphSnapshotStats()

    @staticmethod
    def _node_key(kind: str, raw_id: str) -> str:
        return f"{kind}:{raw_id}"

    def fit(self, df: pd.DataFrame) -> EntityGraphBuilder:
        """Construct entity graph from historical transactions and precompute graph metrics."""
        G = nx.Graph()
        if df.empty:
            self.graph = G
            self.stats = GraphSnapshotStats()
            return self

        work = df
        if self.snapshot_window_days is not None and "timestamp" in df.columns:
            ts = pd.to_datetime(df["timestamp"], utc=True)
            cutoff = ts.max() - pd.Timedelta(days=self.snapshot_window_days)
            work = df.loc[ts >= cutoff]

        edge_weights: dict[tuple[str, str], int] = defaultdict(int)
        dev_users: dict[str, set[str]] = defaultdict(set)
        card_users: dict[str, set[str]] = defaultdict(set)
        node_types: dict[str, str] = {}

        users = work["user_id"].astype(str).to_numpy()
        merchants = work["merchant_id"].astype(str).to_numpy()
        devices = work["device_id"].astype(str).to_numpy()
        cards = work["card_id"].astype(str).to_numpy()

        for u, m, d, c in zip(users, merchants, devices, cards, strict=True):
            nu = f"user:{u}"
            nm = f"merchant:{m}"
            nd = f"device:{d}"
            nc = f"card:{c}"
            node_types[nu] = "user"
            node_types[nm] = "merchant"
            node_types[nd] = "device"
            node_types[nc] = "card"

            # Heterogeneous edges + device-card co-usage edge (creates user-device-card triangles)
            for a, b in ((nu, nm), (nu, nd), (nu, nc), (nd, nc)):
                pair = (a, b) if a < b else (b, a)
                edge_weights[pair] += 1

            dev_users[d].add(u)
            card_users[c].add(u)

        for node, ntype in node_types.items():
            G.add_node(node, node_type=ntype)
        for (a, b), w in edge_weights.items():
            G.add_edge(a, b, weight=w)

        deg = nx.degree_centrality(G)
        k_sample = min(self.betweenness_sample_k, max(1, G.number_of_nodes()))
        bet = nx.betweenness_centrality(G, k=k_sample, normalized=True, seed=self.seed)
        pr = nx.pagerank(G, alpha=self.pagerank_alpha, weight="weight")
        # Compute triangles only for user nodes (avoids O(deg^2) blowup on high-degree merchant hubs)
        user_nodes = [n for n, d in G.nodes(data=True) if d.get("node_type") == "user"]
        tri = nx.triangles(G, nodes=user_nodes) if user_nodes else {}
        part = community_louvain.best_partition(G, weight="weight", random_state=self.seed)

        comm_sizes: dict[int, int] = defaultdict(int)
        for cid in part.values():
            comm_sizes[cid] += 1

        self.graph = G
        self.stats = GraphSnapshotStats(
            degree_centrality=deg,
            betweenness_centrality=bet,
            pagerank=pr,
            triangles=tri,
            community_id=part,
            community_sizes=dict(comm_sizes),
            shared_device_users={k: len(v) for k, v in dev_users.items()},
            shared_card_users={k: len(v) for k, v in card_users.items()},
        )
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Map precomputed graph centrality, community, and ring features onto transactions."""
        if df.empty:
            return pd.DataFrame(index=df.index)

        s = self.stats
        u_nodes = ["user:" + str(x) for x in df["user_id"]]
        m_nodes = ["merchant:" + str(x) for x in df["merchant_id"]]
        d_nodes = ["device:" + str(x) for x in df["device_id"]]
        devs = df["device_id"].astype(str).to_numpy()
        cards = df["card_id"].astype(str).to_numpy()

        comm_ids = np.array([s.community_id.get(nu, -1) for nu in u_nodes], dtype=np.int32)
        comm_sizes = np.array(
            [s.community_sizes.get(int(cid), 1) if cid >= 0 else 1 for cid in comm_ids],
            dtype=np.float32,
        )

        return pd.DataFrame(
            {
                "user_degree_centrality": np.array(
                    [s.degree_centrality.get(nu, 0.0) for nu in u_nodes], dtype=np.float32
                ),
                "device_degree_centrality": np.array(
                    [s.degree_centrality.get(nd, 0.0) for nd in d_nodes], dtype=np.float32
                ),
                "user_betweenness_centrality": np.array(
                    [s.betweenness_centrality.get(nu, 0.0) for nu in u_nodes], dtype=np.float32
                ),
                "user_pagerank": np.array(
                    [s.pagerank.get(nu, 0.0) for nu in u_nodes], dtype=np.float32
                ),
                "merchant_pagerank": np.array(
                    [s.pagerank.get(nm, 0.0) for nm in m_nodes], dtype=np.float32
                ),
                "user_triangle_count": np.array(
                    [s.triangles.get(nu, 0) for nu in u_nodes], dtype=np.float32
                ),
                "graph_community_id": comm_ids,
                "graph_community_size": comm_sizes,
                "shared_device_count": np.array(
                    [s.shared_device_users.get(d, 1) for d in devs], dtype=np.float32
                ),
                "shared_card_count": np.array(
                    [s.shared_card_users.get(c, 1) for c in cards], dtype=np.float32
                ),
            },
            index=df.index,
        )

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)

    def export_subgraph(
        self,
        seed_node: str | None = None,
        max_nodes: int = 120,
    ) -> dict[str, list[dict[str, object]]]:
        """Export nodes and edges formatted for the Fraud Ring Analyzer UI."""
        if self.graph.number_of_nodes() == 0:
            return {"nodes": [], "edges": []}

        if seed_node and seed_node in self.graph:
            sub_nodes = set(nx.ego_graph(self.graph, seed_node, radius=2).nodes())
        else:
            # Pick highest-shared-device cluster or top PageRank nodes
            ranked = sorted(
                self.graph.nodes(),
                key=lambda n: self.stats.pagerank.get(n, 0.0),
                reverse=True,
            )
            sub_nodes = set(ranked[:max_nodes])

        if len(sub_nodes) > max_nodes:
            ranked_sub = sorted(
                sub_nodes,
                key=lambda n: self.stats.pagerank.get(n, 0.0),
                reverse=True,
            )
            sub_nodes = set(ranked_sub[:max_nodes])

        sub = self.graph.subgraph(sub_nodes)
        nodes = [
            {
                "id": n,
                "type": data.get("node_type", n.split(":", 1)[0]),
                "community": self.stats.community_id.get(n, -1),
                "pagerank": round(float(self.stats.pagerank.get(n, 0.0)), 6),
                "degree_centrality": round(float(self.stats.degree_centrality.get(n, 0.0)), 6),
            }
            for n, data in sub.nodes(data=True)
        ]
        edges = [
            {
                "source": u,
                "target": v,
                "weight": int(data.get("weight", 1)),
            }
            for u, v, data in sub.edges(data=True)
        ]
        return {"nodes": nodes, "edges": edges}
