from pathlib import Path
from src.core.graph import Graph
from src.agents.graph_explorer.tools.find_paths import FindPathsTool


def test_find_paths():
    graph = Graph(name="prime", path=Path("data/graphs/prime"))

    find_paths = FindPathsTool(graph)
    args = {
        "src_node_index": 13906,
        "dst_node_index": 67302,
    }
    result = find_paths(args)

    assert "TMX1" in result
