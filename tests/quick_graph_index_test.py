from pathlib import Path
from src.core.graph import Graph

def test_graph_index():
    path = Path("data/graphs/afrimed_graphrag")
    graph = Graph(name="afrimed_graphrag", path=path)
    nodes, scores = graph.index.search("tuberculosis")

    for node, score in zip(nodes, scores):
        print(f"{node.name} ({node.type}) - Score: {score:.3f}")
        print(node.summary)