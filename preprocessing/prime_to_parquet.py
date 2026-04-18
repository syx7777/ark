import json
import os
import pickle

import pandas as pd
import torch

from pathlib import Path

from summary_utils import add_summary_to_prime

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

edge_index = torch.load(DATA_DIR / "raw_graphs/prime/edge_index.pt")
edge_types = torch.load(DATA_DIR / "raw_graphs/prime/edge_types.pt")

with open(DATA_DIR / "raw_graphs/prime/edge_type_dict.pkl", "rb") as f:
    edge_type_dict = pickle.load(f)
    edge_types = [edge_type_dict[int(type)] for type in edge_types]

with open(DATA_DIR / "raw_graphs/prime/node_info.pkl", "rb") as f:
    node_info = pickle.load(f)

edges_df = pd.DataFrame(
    {
        "start_node_index": edge_index[0],
        "end_node_index": edge_index[1],
        "type": edge_types,
    }
)
nodes_df = pd.DataFrame(node_info.values())
nodes_df = nodes_df.drop(columns=["id"])
nodes_df["index"] = nodes_df.index
nodes_df["details"] = nodes_df["details"].apply(lambda x: json.dumps({} if pd.isna(x) else x))

os.makedirs(DATA_DIR / "graphs/prime/", exist_ok=True)
edges_df.to_parquet(DATA_DIR / "graphs/prime/edges.parquet")

nodes_df["summary"] = nodes_df.apply(lambda row: add_summary_to_prime(row), axis=1)
nodes_df[["index", "name", "type", "summary"]].to_parquet(DATA_DIR / "graphs/prime/nodes.parquet")
