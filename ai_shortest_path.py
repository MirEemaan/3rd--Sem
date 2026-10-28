# TEST RUN 
#python -m pip install networkx matplotlib
#python C:\Users\student\Documents\project\ai_shortest_path.py
#CMD: cd /d C:\Users\student\Documents\project
# python ai_shortest_path.py




import heapq
import math
import random
import tkinter as tk
from tkinter import ttk, messagebox

import networkx as nx
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg


# ============================================================
# PROJECT: AI-Based Shortest Path Optimization
# ALGORITHM: A* Search
# NODES: 12 (A-L)
# GRAPH TYPES: Random, Tree, Grid, Circular
# ============================================================

NODES = list("ABCDEFGHIJKL")
NODE_COUNT = len(NODES)
GRAPH_TYPES = ["Random", "Tree", "Grid", "Circular"]


def generate_graph(graph_type, seed=None):
    """Generate a connected graph with 12 nodes."""

    if graph_type == "Random":
        graph = nx.gnp_random_graph(
            NODE_COUNT, 0.25, seed=seed
        )

        # Connect any disconnected components.
        components = [
            list(c) for c in nx.connected_components(graph)
        ]

        for i in range(len(components) - 1):
            graph.add_edge(
                components[i][0],
                components[i + 1][0]
            )

    elif graph_type == "Tree":
        graph = nx.random_labeled_tree(
            NODE_COUNT, seed=seed
        )

    elif graph_type == "Grid":
        graph = nx.grid_2d_graph(3, 4)
        graph = nx.convert_node_labels_to_integers(graph)

    elif graph_type == "Circular":
        graph = nx.cycle_graph(NODE_COUNT)

    else:
        raise ValueError("Please select a valid graph type.")

    # Rename nodes 0-11 to A-L.
    graph = nx.relabel_nodes(
        graph,
        {i: NODES[i] for i in range(NODE_COUNT)}
    )

    # Assign positive edge weights.
    rng = random.Random(seed)

    for u, v in graph.edges():
        graph[u][v]["weight"] = rng.randint(1, 10)

    return graph


def heuristic(node, destination):
    """
    Zero heuristic for guaranteed optimality with positive weights.
    This makes A* behave like Dijkstra's algorithm.
    """
    return 0


def a_star_search(graph, source, destination):
    """Return shortest distance, path, and expanded node count."""

    if source not in graph or destination not in graph:
        return math.inf, [], 0

    if source == destination:
        return 0, [source], 0

    distances = {node: math.inf for node in graph.nodes}
    previous = {node: None for node in graph.nodes}

    distances[source] = 0
    visited = set()
    expanded = 0

    # Queue entries: (f-score, actual cost, node)
    queue = [(heuristic(source, destination), 0, source)]

    while queue:
        _, current_distance, current = heapq.heappop(queue)

        if current in visited:
            continue

        if current_distance != distances[current]:
            continue

        if current == destination:
            break

        visited.add(current)
        expanded += 1

        for neighbor, data in graph[current].items():
            if neighbor in visited:
                continue

            new_distance = (
                current_distance + data["weight"]
            )

            if new_distance < distances[neighbor]:
                distances[neighbor] = new_distance
                previous[neighbor] = current

                priority = (
                    new_distance
                    + heuristic(neighbor, destination)
                )

                heapq.heappush(
                    queue,
                    (priority, new_distance, neighbor)
                )

    if distances[destination] == math.inf:
        return math.inf, [], expanded

    path = []
    current = destination

    while current is not None:
        path.append(current)
        current = previous[current]

    path.reverse()

    return distances[destination], path, expanded


class ShortestPathApp:

    def __init__(self, root):
        self.root = root
        self.root.title(
            "AI-Based Shortest Path Optimization"
        )
        self.root.geometry("1150x820")
        self.root.minsize(900, 680)

        self.graph_type = tk.StringVar(value="Random")
        self.source_var = tk.StringVar(value="A")
        self.destination_var = tk.StringVar(value="L")

        self.graph = generate_graph("Random")
        self.positions = self.create_positions()

        # Heading
        ttk.Label(
            root,
            text="AI-Based Shortest Path Optimization",
            font=("Arial", 20, "bold")
        ).pack(pady=(12, 3))

        ttk.Label(
            root,
            text="A* Search Algorithm | 12 Nodes (A-L)",
            font=("Arial", 10)
        ).pack(pady=(0, 10))

        # Graph selection and action controls
        controls = ttk.Frame(root, padding=8)
        controls.pack(fill="x")

        ttk.Label(
            controls,
            text="Select Graph:"
        ).pack(side="left", padx=(4, 5))

        self.graph_box = ttk.Combobox(
            controls,
            textvariable=self.graph_type,
            values=GRAPH_TYPES,
            state="readonly",
            width=10
        )
        self.graph_box.pack(side="left", padx=(0, 8))

        ttk.Button(
            controls,
            text="Show Selected Graph",
            command=self.show_selected_graph
        ).pack(side="left", padx=3)

        ttk.Button(
            controls,
            text="Generate New Graph",
            command=self.change_graph
        ).pack(side="left", padx=3)

        # Source and destination controls
        ttk.Label(
            controls, text="Source:"
        ).pack(side="left", padx=(12, 4))

        self.source_box = ttk.Combobox(
            controls,
            textvariable=self.source_var,
            values=NODES,
            state="readonly",
            width=4
        )
        self.source_box.pack(side="left", padx=3)

        ttk.Label(
            controls, text="Destination:"
        ).pack(side="left", padx=(8, 4))

        self.destination_box = ttk.Combobox(
            controls,
            textvariable=self.destination_var,
            values=NODES,
            state="readonly",
            width=4
        )
        self.destination_box.pack(side="left", padx=3)

        ttk.Button(
            controls,
            text="Find Shortest Path",
            command=self.find_path
        ).pack(side="left", padx=3)

        ttk.Button(
            controls,
            text="Reset",
            command=self.reset_graph
        ).pack(side="left", padx=3)

        # Result display
        self.result_var = tk.StringVar(
            value="Select a graph type, then click Show Selected Graph."
        )

        ttk.Label(
            root,
            textvariable=self.result_var,
            font=("Arial", 10, "bold"),
            wraplength=1080,
            justify="left"
        ).pack(fill="x", padx=16, pady=8)

        # Matplotlib canvas
        self.figure, self.ax = plt.subplots(figsize=(10, 6))

        self.canvas = FigureCanvasTkAgg(
            self.figure, master=root
        )

        self.canvas.get_tk_widget().pack(
            fill="both",
            expand=True,
            padx=12,
            pady=8
        )

        self.draw_graph()

    def create_positions(self):
        """Create a layout suited to the selected graph."""

        graph_type = self.graph_type.get()

        if graph_type == "Grid":
            return {
                "A": (0, 2), "B": (1, 2),
                "C": (2, 2), "D": (3, 2),
                "E": (0, 1), "F": (1, 1),
                "G": (2, 1), "H": (3, 1),
                "I": (0, 0), "J": (1, 0),
                "K": (2, 0), "L": (3, 0)
            }

        if graph_type == "Circular":
            return nx.circular_layout(
                self.graph, scale=3
            )

        if graph_type == "Tree":
            return nx.spring_layout(
                self.graph, seed=12
            )

        return nx.spring_layout(
            self.graph, seed=42
        )

    def show_selected_graph(self):
        """Display the graph type selected in the dropdown."""

        selected_type = self.graph_type.get()

        self.graph = generate_graph(
            selected_type,
            seed=42
        )

        self.positions = self.create_positions()

        self.result_var.set(
            f"Displaying {selected_type} graph | "
            f"Nodes: {self.graph.number_of_nodes()} | "
            f"Edges: {self.graph.number_of_edges()}"
        )

        self.draw_graph()

    def change_graph(self):
        """Generate a new graph of the selected type."""

        selected_type = self.graph_type.get()

        self.graph = generate_graph(
            selected_type,
            seed=random.randint(0, 1_000_000)
        )

        self.positions = self.create_positions()

        self.result_var.set(
            f"New {selected_type} graph generated | "
            f"Nodes: {self.graph.number_of_nodes()} | "
            f"Edges: {self.graph.number_of_edges()}"
        )

        self.draw_graph()

    def draw_graph(
        self, path=None, source=None, destination=None
    ):
        """Draw the graph and highlight the chosen path."""

        self.ax.clear()
        path = path or []

        path_edges = {
            frozenset((path[i], path[i + 1]))
            for i in range(len(path) - 1)
        }

        edge_colors = []
        edge_widths = []

        for u, v in self.graph.edges():
            if frozenset((u, v)) in path_edges:
                edge_colors.append("#e63946")
                edge_widths.append(4)
            else:
                edge_colors.append("#9ca3af")
                edge_widths.append(1.5)

        node_colors = []

        for node in self.graph.nodes():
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
            self.graph,
            self.positions,
            ax=self.ax,
            edge_color=edge_colors,
            width=edge_widths
        )

        nx.draw_networkx_nodes(
            self.graph,
            self.positions,
            ax=self.ax,
            node_color=node_colors,
            node_size=850,
            edgecolors="#334155",
            linewidths=1.3
        )

        nx.draw_networkx_labels(
            self.graph,
            self.positions,
            ax=self.ax,
            font_size=11,
            font_weight="bold"
        )

        edge_labels = {
            (u, v): str(data["weight"])
            for u, v, data in self.graph.edges(data=True)
        }

        nx.draw_networkx_edge_labels(
            self.graph,
            self.positions,
            edge_labels=edge_labels,
            ax=self.ax,
            font_size=8,
            rotate=False
        )

        self.ax.set_title(
            f"{self.graph_type.get()} Graph - "
            "Red Edges Show the Shortest Path"
        )
        self.ax.axis("off")

        self.figure.tight_layout()
        self.canvas.draw_idle()

    def find_path(self):
        """Run the pathfinding algorithm."""

        source = self.source_var.get()
        destination = self.destination_var.get()

        distance, path, expanded = a_star_search(
            self.graph, source, destination
        )

        if not path:
            self.result_var.set(
                f"No path found from {source} to {destination}."
            )
            self.draw_graph(
                source=source,
                destination=destination
            )
            return

        route = " -> ".join(path)

        self.result_var.set(
            f"Graph: {self.graph_type.get()} | "
            f"Shortest Path: {route} | "
            f"Total Cost: {distance} | "
            f"Expanded Nodes: {expanded}"
        )

        self.draw_graph(
            path=path,
            source=source,
            destination=destination
        )

    def reset_graph(self):
        """Restore the initial selections and graph."""

        self.graph_type.set("Random")
        self.source_var.set("A")
        self.destination_var.set("L")

        self.graph = generate_graph("Random", seed=42)
        self.positions = self.create_positions()

        self.result_var.set(
            "Reset complete. Select a graph and find a path."
        )

        self.draw_graph()


if __name__ == "__main__":
    root = tk.Tk()
    app = ShortestPathApp(root)
    root.mainloop()
