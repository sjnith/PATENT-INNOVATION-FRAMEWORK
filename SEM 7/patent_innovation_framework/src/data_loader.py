import json
import networkx as nx
import matplotlib.pyplot as plt
from typing import List, Dict, Any, Tuple

class PatentDataLoader:
    def __init__(self, filepath: str):
        self.filepath = filepath
        self.graph = nx.DiGraph()

    def load_data(self) -> List[Dict[str, Any]]:
        """Loads patent JSON data."""
        with open(self.filepath, 'r') as f:
            data = json.load(f)
        return data

    def build_knowledge_graph(self, data: List[Dict[str, Any]]) -> nx.DiGraph:
        """Constructs a basic Knowledge Graph from patent metadata."""
        for patent in data:
            pid = patent["patent_id"]
            tech = patent["technology"]
            inventor = patent["inventor"]

            # Add nodes
            self.graph.add_node(pid, type="Patent", title=patent["title"])
            self.graph.add_node(tech, type="Technology")
            self.graph.add_node(inventor, type="Inventor")

            # Add edges (relationships)
            self.graph.add_edge(pid, tech, relation="belongs_to")
            self.graph.add_edge(inventor, pid, relation="invented")
            
        return self.graph

    def visualize_graph(self, output_path: str = "docs/knowledge_graph.png"):
        """Saves a visual representation of the Knowledge Graph."""
        plt.figure(figsize=(10, 8))
        pos = nx.spring_layout(self.graph)
        
        # Color nodes by type
        colors = []
        for node, data in self.graph.nodes(data=True):
            if data.get("type") == "Patent":
                colors.append("lightblue")
            elif data.get("type") == "Technology":
                colors.append("lightgreen")
            else:
                colors.append("lightcoral")
                
        nx.draw(self.graph, pos, with_labels=True, node_color=colors, node_size=2000, font_size=8, font_weight="bold")
        edge_labels = nx.get_edge_attributes(self.graph, 'relation')
        nx.draw_networkx_edge_labels(self.graph, pos, edge_labels=edge_labels, font_color='red')
        
        plt.title("Patent Knowledge Graph")
        plt.savefig(output_path)
        plt.close()
        print(f"Graph visualization saved to {output_path}")

if __name__ == "__main__":
    loader = PatentDataLoader("data/synthetic_patents.json")
    patents = loader.load_data()
    kg = loader.build_knowledge_graph(patents)
    print(f"Knowledge Graph built with {kg.number_of_nodes()} nodes and {kg.number_of_edges()} edges.")
    loader.visualize_graph("docs/knowledge_graph.png")
