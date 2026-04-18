import json
import os
import pickle

import pandas as pd
import torch

from pathlib import Path

from summary_utils import add_summary_to_mag

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

edge_index = torch.load(DATA_DIR / "raw_graphs/mag/edge_index.pt")
edge_types = torch.load(DATA_DIR / "raw_graphs/mag/edge_types.pt")

with open(DATA_DIR / "raw_graphs/mag/edge_type_dict.pkl", "rb") as f:
    edge_type_dict = pickle.load(f)
    edge_types = [edge_type_dict[int(type)] for type in edge_types]

with open(DATA_DIR / "raw_graphs/mag/node_info.pkl", "rb") as f:
    node_info = pickle.load(f)

edges_df = pd.DataFrame(
    {
        "start_node_index": edge_index[0],
        "end_node_index": edge_index[1],
        "type": edge_types,
    }
)
nodes_df = pd.DataFrame(node_info.values())
nodes_df["index"] = nodes_df.index

os.makedirs(DATA_DIR / "graphs/mag/", exist_ok=True)

edges_df.to_parquet(DATA_DIR / "graphs/mag/edges.parquet")

print("Adding names...")
name_column = {
    "paper": "title",
    "author": "DisplayName",
    "institution": "DisplayName",
    "field_of_study": "DisplayName",
}

nodes_df["name"] = nodes_df.apply(lambda row: row[name_column[row["type"]]], axis=1)

print("Adding summaries...")
nodes_df["summary"] = nodes_df.apply(lambda row: add_summary_to_mag(row), axis=1)

print("Saving nodes...")
nodes_df["name"] = nodes_df["name"].astype(str)
nodes_df[["index", "name", "type", "summary"]].to_parquet(DATA_DIR / "graphs/mag/nodes.parquet")
