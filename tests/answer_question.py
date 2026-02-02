from src.agents.graph_explorer.graph_explorer import GraphExplorerAgent

from src.models.LiteLLMModel import LiteLLMModel
from src.models.QwenModel import QwenModel
from src.core.graph import Graph
from pathlib import Path
from src.servers.VLLMServer import VLLMServer
from src.models.VLLMQwenModel import VLLMQwenModel
import time


def test_answer_question(backend: str = "transformers"):
    graph = Graph(name="afrimed_graphrag", path=Path("data/graphs/afrimed_graphrag"))

    with open("src/agents/graph_explorer/prompts/example_system_prompt.md", "r") as f:
        if len(graph.edge_types) > 10:
            edge_types = "too many edge types"
        else:
            edge_types = graph.edge_types

        system_prompt = f.read().format(node_types=graph.node_types, edge_types=edge_types)

    question = "What is the treatment for tuberculosis?"

    if backend == "vllm":
        server = VLLMServer(model="Qwen/Qwen3-4B")
        model = VLLMQwenModel(name="Qwen/Qwen3-4B", server=server)
    elif backend == "transformers":
        model = QwenModel(name="Qwen/Qwen3-4B")
    elif backend == "litellm":
        model = LiteLLMModel(name="azure/gpt-4.1")

    print(f"Starting search with {backend} backend...")
    start_time = time.time()
    agent = GraphExplorerAgent(graph=graph, model=model, system_prompt=system_prompt)
    nodes = agent.find_nodes(query=f"Find nodes that answer the question: {question}")
    end_time = time.time()
    print(f"Time taken with {backend} backend: {end_time - start_time} seconds")
    print([node.name for node in nodes])
