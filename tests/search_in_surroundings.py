from pathlib import Path
from src.core.graph import Graph
from src.agents.graph_explorer.tools.search_in_graph import SearchInGraphTool
from src.agents.graph_explorer.tools.search_in_surroundings import SearchInSurroundingsTool


def test_search_in_surroundings():
    graph = Graph(name="prime", path=Path("data/graphs/prime"))

    search_in_surroundings = SearchInSurroundingsTool(graph)
    args = {
        "node_index": 13906,
        "query": "",
        "node_type": "anatomy",
        "edge_type": "expression absent",
        "k": 1,
    }
    result = search_in_surroundings(args)
    
    assert "nephron tubule" in result
