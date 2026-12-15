from fractions import Fraction

import networkx as nx

from .graph_closure import SINK, SOURCE


def fixed(c, rational=False):
    graph = nx.DiGraph()
    graph.add_nodes_from([SOURCE, SINK, *c.weights])
    numeric = (lambda w: Fraction(str(w))) if rational else float
    hard = 1 + sum(abs(numeric(w)) for w in c.weights.values())

    def arc(a, b, cap):
        prev = graph.get_edge_data(a, b, {}).get("capacity", 0)
        graph.add_edge(a, b, capacity=prev + cap)

    for a, b in c.arcs:
        arc(a, b, hard)
    for node, weight in c.weights.items():
        w = numeric(weight)
        if w > 0:
            arc(node, SINK, w)
        elif w < 0:
            arc(SOURCE, node, -w)
    # Recover source-reachable vertices in a residual network. NetworkX's
    # reverse sink partition can lose saturated floating-point residuals.
    residual = nx.algorithms.flow.edmonds_karp(graph, SOURCE, SINK, capacity="capacity")
    seen = {SOURCE}
    stack = [SOURCE]
    while stack:
        a = stack.pop()
        for b, edge in residual[a].items():
            if b not in seen and edge["capacity"] > edge["flow"]:
                seen.add(b)
                stack.append(b)
    return c.recover(seen)
