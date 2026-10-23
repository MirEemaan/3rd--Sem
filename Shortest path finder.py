import heapq
import tkinter as tk
from tkinter import ttk, messagebox

import matplotlib
matplotlib.use("TkAgg")
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg


# ------------------------------------------------------------
# Graph data: each edge is (start_node, end_node, distance)
# All distances must be non-negative for Dijkstra's algorithm.
# ------------------------------------------------------------
EDGES = [
    ("A", "B", 4),
    ("A", "C", 2),
    ("C", "B", 1),
    ("B", "D", 5),
    ("C", "D", 8),
    ("B", "E", 7),
    ("D", "E", 2),
    ("D", "F", 6),
    ("E", "F", 3),
]


def dijkstra(graph, source, destination):
    """Return (shortest_distance, path); path is [] if unreachable."""
    distances = {node: float("inf") for node in graph}
    previous = {node: None for node in graph}
    distances[source] = 0
    priority_queue = [(0, source)]

    while priority_queue:
        current_distance, current_node = heapq.heappop(priority_queue)

        # Ignore outdated queue entries.
        if current_distance != distances[current_node]:
            continue

        if current_node == destination:
            break

        for neighbor, weight in graph[current_node].items():
            new_distance = current_distance + weight
            if new_distance < distances[neighbor]:
                distances[neighbor] = new_distance
                previous[neighbor] = current_node
                heapq.heappush(priority_queue, (new_distance, neighbor))

    if distances[destination] == float("inf"):
        return float("inf"), []

    path = []
    node = destination
    while node is not None:
        path.append(node)
        node = previous[node]
    path.reverse()

    return distances[destination], path


class ShortestPathApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Shortest Path Finder — Dijkstra's Algorithm")
        self.root.geometry("1000x720")
        self.root.minsize(780, 580)

        # Build adjacency list for Dijkstra and a NetworkX graph for drawing.
        self.graph = {}
        self.visual_graph = nx.Graph()
        for u, v, weight in EDGES:
            self.graph.setdefault(u, {})[v] = weight
            self.graph.setdefault(v, {})[u] = weight
            self.visual_graph.add_edge(u, v, weight=weight)

        self.nodes = sorted(self.graph)
        self.positions = nx.spring_layout(self.visual_graph, seed=7)

        title = ttk.Label(
            root,
            text="Shortest Path Finder",
            font=("Arial", 20, "bold")
        )
        title.pack(pady=(12, 2))

        subtitle = ttk.Label(
            root,
            text="Choose a source and destination to visualize Dijkstra's algorithm."
        )
        subtitle.pack(pady=(0, 10))

        controls = ttk.Frame(root, padding=8)
        controls.pack(fill="x")

        ttk.Label(controls, text="Source:").pack(side="left", padx=(4, 6))
        self.source_var = tk.StringVar(value=self.nodes[0])
        self.source_box = ttk.Combobox(
            controls, textvariable=self.source_var,
            values=self.nodes, state="readonly", width=7
        )
        self.source_box.pack(side="left", padx=(0, 16))

        ttk.Label(controls, text="Destination:").pack(side="left", padx=(0, 6))
        self.destination_var = tk.StringVar(value=self.nodes[-1])
        self.destination_box = ttk.Combobox(
            controls, textvariable=self.destination_var,
            values=self.nodes, state="readonly", width=7
        )
        self.destination_box.pack(side="left", padx=(0, 16))

        ttk.Button(
            controls, text="Find Shortest Path",
            command=self.find_path
        ).pack(side="left", padx=4)

        ttk.Button(
            controls, text="Reset",
            command=self.reset_graph
        ).pack(side="left", padx=4)

        self.result_var = tk.StringVar(value="Select nodes, then click Find Shortest Path.")
        ttk.Label(
            root, textvariable=self.result_var,
            font=("Arial", 11, "bold"), wraplength=900
        ).pack(fill="x", padx=16, pady=8)

        self.figure, self.ax = plt.subplots(figsize=(8.5, 5.2))
        self.figure.tight_layout()
        self.canvas = FigureCanvasTkAgg(self.figure, master=root)
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=12, pady=8)

        self.draw_graph()

    def draw_graph(self, path=None, source=None, destination=None):
        """Draw all graph edges and highlight the selected shortest path."""
        self.ax.clear()
        path = path or []
        path_edges = {
            frozenset((path[i], path[i + 1]))
            for i in range(len(path) - 1)
        }

        edge_colors = [
            "#e63946" if frozenset(edge) in path_edges else "#9aa0a6"
            for edge in self.visual_graph.edges()
        ]
        edge_widths = [
            3.5 if frozenset(edge) in path_edges else 1.5
            for edge in self.visual_graph.edges()
        ]

        node_colors = []
        for node in self.visual_graph.nodes():
            if node == source and node == destination:
                node_colors.append("#9b5de5")
            elif node == source:
                node_colors.append("#2a9d8f")
            elif node == destination:
                node_colors.append("#f4a261")
            elif node in path:
                node_colors.append("#ffd166")
            else:
                node_colors.append("#dbeafe")

        nx.draw_networkx_edges(
            self.visual_graph, self.positions, ax=self.ax,
            edge_color=edge_colors, width=edge_widths
        )
        nx.draw_networkx_nodes(
            self.visual_graph, self.positions, ax=self.ax,
            node_color=node_colors, node_size=1000,
            edgecolors="#334155", linewidths=1.2
        )
        nx.draw_networkx_labels(
            self.visual_graph, self.positions, ax=self.ax,
            font_size=12, font_weight="bold"
        )

        edge_labels = nx.get_edge_attributes(self.visual_graph, "weight")
        nx.draw_networkx_edge_labels(
            self.visual_graph, self.positions, edge_labels=edge_labels,
            ax=self.ax, font_size=10, label_pos=0.5
        )

        self.ax.set_title("Weighted Graph (edge labels show distances)")
        self.ax.axis("off")
        self.figure.tight_layout()
        self.canvas.draw_idle()

    def find_path(self):
        source = self.source_var.get()
        destination = self.destination_var.get()

        if source not in self.graph or destination not in self.graph:
            messagebox.showerror("Invalid selection", "Choose valid graph nodes.")
            return

        distance, path = dijkstra(self.graph, source, destination)

        if not path:
            self.result_var.set(f"No route exists from {source} to {destination}.")
            self.draw_graph(source=source, destination=destination)
            return

        route_text = " → ".join(path)
        self.result_var.set(
            f"Shortest path: {route_text}    |    Total distance: {distance}"
        )
        self.draw_graph(path=path, source=source, destination=destination)

    def reset_graph(self):
        self.source_var.set(self.nodes[0])
        self.destination_var.set(self.nodes[-1])
        self.result_var.set("Graph reset. Select nodes and find a new route.")
        self.draw_graph()


if __name__ == "__main__":
    root = tk.Tk()
    app = ShortestPathApp(root)
    root.mainloop()
