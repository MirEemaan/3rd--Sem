# TEST RUN 
#python -m pip install networkx matplotlib
#python "C:\Users\student\Documents\project\ai_shortest_path.py"
#CMD: cd /d C:\Users\student\Documents\project
# python ai_shortest_path.py



import heapq
import math
import tkinter as tk
from tkinter import ttk, messagebox

import networkx as nx
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg


# ============================================================
# PROJECT: Shortest Path Optimization Using AI-Based Algorithms
# ALGORITHM: A* (A-Star) Search
# TOTAL NODES: 12 (A to L)
# ============================================================

# Coordinates determine graph layout and edge weights.
POSITIONS = {
    "A": (0, 3),
    "B": (2, 4),
    "C": (2, 2),
    "D": (4, 4),
    "E": (4, 2),
    "F": (6, 4),
    "G": (6, 2),
    "H": (8, 4),
    "I": (8, 2),
    "J": (10, 4),
    "K": (10, 2),
    "L": (12, 3),
}

# Undirected connections between nodes.
EDGES = [
    ("A", "B"),
    ("A", "C"),
    ("B", "C"),
    ("B", "D"),
    ("C", "E"),
    ("D", "E"),
    ("D", "F"),
    ("E", "G"),
    ("F", "G"),
    ("F", "H"),
    ("G", "I"),
    ("H", "I"),
    ("H", "J"),
    ("I", "K"),
    ("J", "K"),
    ("J", "L"),
    ("K", "L"),
    ("D", "G"),
    ("E", "F"),
]


def distance_between(a, b):
    """Calculate Euclidean distance between two nodes."""
    x1, y1 = POSITIONS[a]
    x2, y2 = POSITIONS[b]
    return math.hypot(x2 - x1, y2 - y1)


def heuristic(node, goal):
    """Estimate remaining distance to the destination."""
    return distance_between(node, goal)


def build_graph():
    """Create the weighted graph."""
    graph = nx.Graph()
    graph.add_nodes_from(POSITIONS.keys())

    for u, v in EDGES:
        graph.add_edge(
            u, v,
            weight=distance_between(u, v)
        )

    return graph


def a_star_search(graph, source, destination):
    """
    Run A* search.

    Returns:
        shortest_distance, path, expanded_nodes
    """
    if source not in graph or destination not in graph:
        return math.inf, [], 0

    if source == destination:
        return 0.0, [source], 0

    g_score = {node: math.inf for node in graph.nodes}
    g_score[source] = 0.0

    came_from = {}
    closed = set()
    expanded = 0

    # Queue items: (estimated total cost, actual cost, node)
    queue = [
        (heuristic(source, destination), 0.0, source)
    ]

    while queue:
        _, current_g, current = heapq.heappop(queue)

        if current in closed:
            continue

        if current_g > g_score[current]:
            continue

        if current == destination:
            path = [destination]

            while path[-1] != source:
                path.append(came_from[path[-1]])

            path.reverse()
            return g_score[destination], path, expanded

        closed.add(current)
        expanded += 1

        for neighbor, data in graph[current].items():
            if neighbor in closed:
                continue

            tentative_g = current_g + data["weight"]

            if tentative_g < g_score[neighbor]:
                came_from[neighbor] = current
                g_score[neighbor] = tentative_g

                f_score = (
                    tentative_g + heuristic(neighbor, destination)
                )

                heapq.heappush(
                    queue,
                    (f_score, tentative_g, neighbor)
                )

    return math.inf, [], expanded


class ShortestPathApp:

    def __init__(self, root):
        self.root = root
        self.root.title(
            "AI-Based Shortest Path Optimization - A* Search"
        )
        self.root.geometry("1100x800")
        self.root.minsize(850, 650)

        self.graph = build_graph()
        self.nodes = sorted(self.graph.nodes)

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

        # Controls
        controls = ttk.Frame(root, padding=8)
        controls.pack(fill="x")

        ttk.Label(
            controls, text="Source:"
        ).pack(side="left", padx=(5, 6))

        self.source_var = tk.StringVar(value="A")

        self.source_box = ttk.Combobox(
            controls,
            textvariable=self.source_var,
            values=self.nodes,
            state="readonly",
            width=8
        )
        self.source_box.pack(side="left", padx=(0, 18))

        ttk.Label(
            controls, text="Destination:"
        ).pack(side="left", padx=(0, 6))

        self.destination_var = tk.StringVar(value="L")

        self.destination_box = ttk.Combobox(
            controls,
            textvariable=self.destination_var,
            values=self.nodes,
            state="readonly",
            width=8
        )
        self.destination_box.pack(side="left", padx=(0, 18))

        ttk.Button(
            controls,
            text="Find Optimal Path",
            command=self.find_path
        ).pack(side="left", padx=4)

        ttk.Button(
            controls,
            text="Reset",
            command=self.reset_graph
        ).pack(side="left", padx=4)

        # Result display
        self.result_var = tk.StringVar(
            value="Select a source and destination to begin."
        )

        ttk.Label(
            root,
            textvariable=self.result_var,
            font=("Arial", 10, "bold"),
            wraplength=1030,
            justify="left"
        ).pack(fill="x", padx=16, pady=8)

        # Graph display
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

    def draw_graph(
        self, path=None, source=None, destination=None
    ):
        """Draw the weighted graph and highlight the route."""
        self.ax.clear()
        path = path or []

        path_edges = {
            frozenset((path[i], path[i + 1]))
            for i in range(len(path) - 1)
        }

        edge_colors = []
        edge_widths = []

        for u, v in self.graph.edges:
            if frozenset((u, v)) in path_edges:
                edge_colors.append("#e63946")
                edge_widths.append(4)
            else:
                edge_colors.append("#9ca3af")
                edge_widths.append(1.5)

        node_colors = []

        for node in self.graph.nodes:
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
            POSITIONS,
            ax=self.ax,
            edge_color=edge_colors,
            width=edge_widths
        )

        nx.draw_networkx_nodes(
            self.graph,
            POSITIONS,
            ax=self.ax,
            node_color=node_colors,
            node_size=850,
            edgecolors="#334155",
            linewidths=1.3
        )

        nx.draw_networkx_labels(
            self.graph,
            POSITIONS,
            ax=self.ax,
            font_size=11,
            font_weight="bold"
        )

        edge_labels = {
            (u, v): f"{data['weight']:.1f}"
            for u, v, data in self.graph.edges(data=True)
        }

        nx.draw_networkx_edge_labels(
            self.graph,
            POSITIONS,
            edge_labels=edge_labels,
            ax=self.ax,
            font_size=8,
            rotate=False
        )

        self.ax.set_title(
            "Weighted Graph - Red Edges Show the Optimal Path"
        )
        self.ax.axis("off")

        self.figure.tight_layout()
        self.canvas.draw_idle()

    def find_path(self):
        source = self.source_var.get()
        destination = self.destination_var.get()

        if source not in self.graph or destination not in self.graph:
            messagebox.showerror(
                "Invalid Selection",
                "Please select valid graph nodes."
            )
            return

        distance, path, expanded = a_star_search(
            self.graph, source, destination
        )

        if not path:
            self.result_var.set(
                f"No route exists from {source} to {destination}."
            )
            self.draw_graph(
                source=source,
                destination=destination
            )
            return

        route_text = " -> ".join(path)

        self.result_var.set(
            f"Optimal Path: {route_text}  |  "
            f"Total Distance: {distance:.2f}  |  "
            f"Expanded Nodes: {expanded}"
        )

        self.draw_graph(
            path=path,
            source=source,
            destination=destination
        )

    def reset_graph(self):
        self.source_var.set("A")
        self.destination_var.set("L")

        self.result_var.set(
            "Graph reset. Select nodes to find another route."
        )

        self.draw_graph()


if __name__ == "__main__":
    root = tk.Tk()
    app = ShortestPathApp(root)
    root.mainloop()
