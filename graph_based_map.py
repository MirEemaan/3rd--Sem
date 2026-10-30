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
# PROJECT: AI-Based Smart Map Navigation & Optimization
# ALGORITHM: A* Search (with Euclidean Heuristic) vs. Dijkstra
# NODES: 12 Locations (A-L)
# FEATURES: Live Traffic, Roadblocks, Waypoints, Route Modes
# FILE: E:\Project\ai_shortest_path.py
# ============================================================

NODES = list("ABCDEFGHIJKL")
NODE_COUNT = len(NODES)
GRAPH_TYPES = ["Random", "Tree", "Grid", "Circular"]
ROUTE_MODES = ["Fastest Time (Traffic)", "Shortest Distance (km)"]


def create_positions(graph, graph_type):
    """Create fixed spatial coordinates for nodes so distances are consistent."""
    if graph_type == "Grid":
        return {
            "A": (0, 2), "B": (1, 2), "C": (2, 2), "D": (3, 2),
            "E": (0, 1), "F": (1, 1), "G": (2, 1), "H": (3, 1),
            "I": (0, 0), "J": (1, 0), "K": (2, 0), "L": (3, 0)
        }
    elif graph_type == "Circular":
        return nx.circular_layout(graph, scale=3)
    elif graph_type == "Tree":
        return nx.spring_layout(graph, seed=12, scale=3)
    else:
        return nx.spring_layout(graph, seed=42, scale=3)


def generate_graph(graph_type, seed=42):
    """Generate a connected map network with realistic distances and traffic."""
    if graph_type == "Random":
        graph = nx.gnp_random_graph(NODE_COUNT, 0.28, seed=seed)
        components = [list(c) for c in nx.connected_components(graph)]
        for i in range(len(components) - 1):
            graph.add_edge(components[i][0], components[i + 1][0])
    elif graph_type == "Tree":
        graph = nx.random_labeled_tree(NODE_COUNT, seed=seed)
    elif graph_type == "Grid":
        graph = nx.grid_2d_graph(3, 4)
        graph = nx.convert_node_labels_to_integers(graph)
    elif graph_type == "Circular":
        graph = nx.cycle_graph(NODE_COUNT)
    else:
        raise ValueError("Please select a valid graph type.")

    graph = nx.relabel_nodes(graph, {i: NODES[i] for i in range(NODE_COUNT)})
    positions = create_positions(graph, graph_type)

    # Calculate road distances (km) from spatial coordinates so heuristic is admissible
    for u, v in graph.edges():
        x1, y1 = positions[u]
        x2, y2 = positions[v]
        straight_dist = math.hypot(x2 - x1, y2 - y1)
        # Road distance in km (scaled and rounded, always >= straight_dist * 4)
        road_km = max(1, round(straight_dist * 4.5))
        graph[u][v]["distance"] = road_km
        graph[u][v]["traffic"] = 1.0      # 1.0 = Clear, 1.8 = Moderate, 3.2 = Heavy
        graph[u][v]["blocked"] = False    # True = Road Closed

    return graph, positions


def heuristic(node, destination, positions):
    """
    Euclidean GPS straight-line heuristic.
    Scaled by 3.5 so it never overestimates actual road distance (admissible).
    """
    x1, y1 = positions[node]
    x2, y2 = positions[destination]
    return math.hypot(x2 - x1, y2 - y1) * 3.5


def edge_cost(data, mode):
    """Calculate dynamic edge cost based on selected routing mode and traffic."""
    if data.get("blocked", False):
        return math.inf
    if mode == "Shortest Distance (km)":
        return data["distance"]
    # Fastest Time: distance weighted by traffic multiplier
    return round(data["distance"] * data.get("traffic", 1.0), 1)


def a_star_search(graph, source, destination, positions, mode="Fastest Time (Traffic)", use_heuristic=True):
    """
    Run A* Search (or Dijkstra if use_heuristic=False).
    Returns: (total_cost, path_list, expanded_nodes_count)
    """
    if source not in graph or destination not in graph:
        return math.inf, [], 0

    if source == destination:
        return 0, [source], 0

    distances = {node: math.inf for node in graph.nodes}
    previous = {node: None for node in graph.nodes}
    distances[source] = 0
    visited = set()
    expanded = 0

    h_start = heuristic(source, destination, positions) if use_heuristic else 0
    queue = [(h_start, 0, source)]

    while queue:
        _, current_distance, current = heapq.heappop(queue)

        if current in visited:
            continue
        if current_distance > distances[current]:
            continue
        if current == destination:
            break

        visited.add(current)
        expanded += 1

        for neighbor, data in graph[current].items():
            if neighbor in visited:
                continue

            cost = edge_cost(data, mode)
            if cost == math.inf:
                continue

            new_distance = current_distance + cost

            if new_distance < distances[neighbor]:
                distances[neighbor] = new_distance
                previous[neighbor] = current
                h_val = heuristic(neighbor, destination, positions) if use_heuristic else 0
                priority = new_distance + h_val
                heapq.heappush(queue, (priority, new_distance, neighbor))

    if distances[destination] == math.inf:
        return math.inf, [], expanded

    path = []
    current = destination
    while current is not None:
        path.append(current)
        current = previous[current]
    path.reverse()

    return round(distances[destination], 1), path, expanded


def compute_route_metrics(graph, path):
    """Calculate total physical distance (km) and estimated travel time (mins) for a path."""
    total_km = 0
    total_mins = 0.0
    for i in range(len(path) - 1):
        u, v = path[i], path[i + 1]
        data = graph[u][v]
        km = data["distance"]
        traffic = data.get("traffic", 1.0)
        total_km += km
        # Assume base speed 60 km/h (1 km = 1 min), slowed down by traffic multiplier
        total_mins += km * traffic
    return total_km, round(total_mins, 1)


class ShortestPathApp:

    def __init__(self, root):
        self.root = root
        self.root.title("AI-Based Smart Map Navigation System (A* Search)")
        self.root.geometry("1220x860")
        self.root.minsize(1000, 720)
        self.root.protocol("WM_DELETE_WINDOW", self.root.quit)

        self.graph_type = tk.StringVar(value="Random")
        self.route_mode = tk.StringVar(value=ROUTE_MODES[0])
        self.source_var = tk.StringVar(value="A")
        self.waypoint_var = tk.StringVar(value="None")
        self.destination_var = tk.StringVar(value="L")
        self.road_u_var = tk.StringVar(value="A")
        self.road_v_var = tk.StringVar(value="B")

        self.graph, self.positions = generate_graph("Random", seed=42)
        self.last_path = []

        # Heading
        ttk.Label(
            root,
            text="AI-Based Smart Map Navigation & Route Optimization",
            font=("Arial", 18, "bold")
        ).pack(pady=(10, 2))

        ttk.Label(
            root,
            text="A* Search with GPS Heuristic | Live Traffic, Roadblocks, Waypoints & Dijkstra Benchmark",
            font=("Arial", 10)
        ).pack(pady=(0, 8))

        # --- Control Bar 1: Map & Route Settings ---
        row1 = ttk.Frame(root, padding=(10, 4))
        row1.pack(fill="x")

        ttk.Label(row1, text="Map Type:").pack(side="left", padx=(2, 4))
        self.graph_box = ttk.Combobox(
            row1, textvariable=self.graph_type, values=GRAPH_TYPES, state="readonly", width=9
        )
        self.graph_box.pack(side="left", padx=(0, 6))
        self.graph_box.bind("<<ComboboxSelected>>", lambda e: self.show_selected_graph())

        ttk.Button(row1, text="New Map", command=self.change_graph).pack(side="left", padx=3)

        ttk.Label(row1, text="Mode:").pack(side="left", padx=(10, 4))
        self.mode_box = ttk.Combobox(
            row1, textvariable=self.route_mode, values=ROUTE_MODES, state="readonly", width=21
        )
        self.mode_box.pack(side="left", padx=3)
        self.mode_box.bind("<<ComboboxSelected>>", lambda e: self.find_path())

        ttk.Label(row1, text="Start:").pack(side="left", padx=(10, 3))
        ttk.Combobox(row1, textvariable=self.source_var, values=NODES, state="readonly", width=3).pack(side="left")

        ttk.Label(row1, text="Via (Stop):").pack(side="left", padx=(8, 3))
        ttk.Combobox(
            row1, textvariable=self.waypoint_var, values=["None"] + NODES, state="readonly", width=5
        ).pack(side="left")

        ttk.Label(row1, text="Dest:").pack(side="left", padx=(8, 3))
        ttk.Combobox(row1, textvariable=self.destination_var, values=NODES, state="readonly", width=3).pack(side="left")

        ttk.Button(row1, text="Find Best Route", command=self.find_path).pack(side="left", padx=(10, 3))
        ttk.Button(row1, text="Reset", command=self.reset_graph).pack(side="left", padx=3)

        # --- Control Bar 2: Live Map Conditions (Traffic & Roadblocks) ---
        row2 = ttk.Frame(root, padding=(10, 4))
        row2.pack(fill="x")

        ttk.Label(row2, text="Live Conditions:", font=("Arial", 9, "bold")).pack(side="left", padx=(2, 6))
        ttk.Button(row2, text="Simulate Live Traffic", command=self.simulate_traffic).pack(side="left", padx=3)
        ttk.Button(row2, text="Clear Traffic", command=self.clear_traffic).pack(side="left", padx=3)

        ttk.Separator(row2, orient="vertical").pack(side="left", fill="y", padx=12)

        ttk.Label(row2, text="Roadblock Between:").pack(side="left", padx=(2, 4))
        ttk.Combobox(row2, textvariable=self.road_u_var, values=NODES, state="readonly", width=3).pack(side="left")
        ttk.Label(row2, text="&").pack(side="left", padx=3)
        ttk.Combobox(row2, textvariable=self.road_v_var, values=NODES, state="readonly", width=3).pack(side="left")
        ttk.Button(row2, text="Toggle Roadblock", command=self.toggle_roadblock).pack(side="left", padx=6)

        # Result & Benchmark Banner
        self.result_var = tk.StringVar(
            value="Map ready. Click 'Find Best Route' or 'Simulate Live Traffic' to test dynamic routing."
        )
        ttk.Label(
            root,
            textvariable=self.result_var,
            font=("Arial", 10, "bold"),
            wraplength=1180,
            justify="left"
        ).pack(fill="x", padx=14, pady=6)

        # Matplotlib Canvas
        self.figure, self.ax = plt.subplots(figsize=(10.5, 6))
        self.canvas = FigureCanvasTkAgg(self.figure, master=root)
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=12, pady=6)

        self.draw_graph()

    def show_selected_graph(self):
        """Display the selected map layout."""
        selected_type = self.graph_type.get()
        self.graph, self.positions = generate_graph(selected_type, seed=42)
        self.last_path = []
        self.result_var.set(
            f"Displaying {selected_type} Map | Locations: {self.graph.number_of_nodes()} | "
            f"Roads: {self.graph.number_of_edges()}"
        )
        self.draw_graph()

    def change_graph(self):
        """Generate a new random seed for the selected map."""
        selected_type = self.graph_type.get()
        self.graph, self.positions = generate_graph(selected_type, seed=random.randint(1, 100_000))
        self.last_path = []
        self.result_var.set(
            f"Generated new {selected_type} Map | Locations: {self.graph.number_of_nodes()} | "
            f"Roads: {self.graph.number_of_edges()}"
        )
        self.draw_graph()

    def simulate_traffic(self):
        """Randomly assign Clear, Moderate, or Heavy traffic to roads."""
        for u, v in self.graph.edges():
            if not self.graph[u][v].get("blocked", False):
                self.graph[u][v]["traffic"] = random.choices(
                    [1.0, 1.8, 3.2], weights=[0.5, 0.3, 0.2]
                )[0]
        if self.last_path:
            self.find_path()
        else:
            self.result_var.set("Live traffic updated! Green = Clear, Orange = Moderate, Red = Heavy Congestion.")
            self.draw_graph()

    def clear_traffic(self):
        """Reset all roads to clear traffic."""
        for u, v in self.graph.edges():
            self.graph[u][v]["traffic"] = 1.0
        if self.last_path:
            self.find_path()
        else:
            self.result_var.set("All traffic cleared (normal speeds restored).")
            self.draw_graph()

    def toggle_roadblock(self):
        """Block or unblock a specific road between two nodes."""
        u = self.road_u_var.get()
        v = self.road_v_var.get()

        if not self.graph.has_edge(u, v):
            messagebox.showwarning("No Direct Road", f"There is no direct road connecting {u} and {v}.")
            return

        current_state = self.graph[u][v].get("blocked", False)
        self.graph[u][v]["blocked"] = not current_state
        status = "BLOCKED (Closed)" if not current_state else "OPENED"

        if self.last_path:
            self.find_path()
        else:
            self.result_var.set(f"Road {u} <-> {v} is now {status}.")
            self.draw_graph()

    def find_path(self):
        """Compute optimal route using A* and compare expanded nodes with Dijkstra."""
        source = self.source_var.get()
        waypoint = self.waypoint_var.get()
        destination = self.destination_var.get()
        mode = self.route_mode.get()

        if waypoint != "None" and waypoint not in (source, destination):
            # Multi-stop routing: Source -> Waypoint -> Destination
            cost1, path1, exp_a1 = a_star_search(self.graph, source, waypoint, self.positions, mode, True)
            cost2, path2, exp_a2 = a_star_search(self.graph, waypoint, destination, self.positions, mode, True)

            _, _, exp_d1 = a_star_search(self.graph, source, waypoint, self.positions, mode, False)
            _, _, exp_d2 = a_star_search(self.graph, waypoint, destination, self.positions, mode, False)

            if not path1 or not path2:
                self.last_path = []
                self.result_var.set(f"No valid route found from {source} to {destination} via {waypoint} (check roadblocks).")
                self.draw_graph(source=source, destination=destination, waypoint=waypoint)
                return

            full_path = path1 + path2[1:]
            exp_astar = exp_a1 + exp_a2
            exp_dijkstra = exp_d1 + exp_d2
        else:
            waypoint = None
            _, full_path, exp_astar = a_star_search(self.graph, source, destination, self.positions, mode, True)
            _, _, exp_dijkstra = a_star_search(self.graph, source, destination, self.positions, mode, False)

            if not full_path:
                self.last_path = []
                self.result_var.set(f"No valid route found from {source} to {destination}! Roadblocks may be isolating the destination.")
                self.draw_graph(source=source, destination=destination)
                return

        self.last_path = full_path
        total_km, total_mins = compute_route_metrics(self.graph, full_path)
        route_str = " -> ".join(full_path)

        self.result_var.set(
            f"Best Route: {route_str}  |  Distance: {total_km} km  |  Est. Time: {total_mins} mins  |  "
            f"AI Efficiency (Nodes Expanded): A* = {exp_astar} vs. Dijkstra = {exp_dijkstra}"
        )

        self.draw_graph(path=full_path, source=source, destination=destination, waypoint=waypoint)

    def draw_graph(self, path=None, source=None, destination=None, waypoint=None):
        """Render the map, traffic colors, roadblocks, and highlighted optimal route."""
        self.ax.clear()
        path = path or []

        path_edges = {
            frozenset((path[i], path[i + 1]))
            for i in range(len(path) - 1)
        }

        normal_edges = []
        normal_colors = []
        normal_widths = []
        blocked_edges = []
        route_edges = []

        for u, v, data in self.graph.edges(data=True):
            edge_set = frozenset((u, v))
            if data.get("blocked", False):
                blocked_edges.append((u, v))
            elif edge_set in path_edges:
                route_edges.append((u, v))
            else:
                normal_edges.append((u, v))
                traffic = data.get("traffic", 1.0)
                if traffic >= 3.0:
                    normal_colors.append("#ef4444")   # Heavy Traffic (Red)
                    normal_widths.append(2.2)
                elif traffic > 1.0:
                    normal_colors.append("#f59e0b")   # Moderate Traffic (Orange)
                    normal_widths.append(2.0)
                else:
                    normal_colors.append("#22c55e")   # Clear Road (Green)
                    normal_widths.append(1.6)

        # 1. Draw normal open roads
        if normal_edges:
            nx.draw_networkx_edges(
                self.graph, self.positions, edgelist=normal_edges,
                edge_color=normal_colors, width=normal_widths, ax=self.ax
            )

        # 2. Draw blocked roads (dashed dark grey)
        if blocked_edges:
            nx.draw_networkx_edges(
                self.graph, self.positions, edgelist=blocked_edges,
                edge_color="#475569", width=2.0, style="dashed", ax=self.ax
            )

        # 3. Draw active shortest path (thick blue navigation line like Google Maps)
        if route_edges:
            nx.draw_networkx_edges(
                self.graph, self.positions, edgelist=route_edges,
                edge_color="#2563eb", width=4.8, ax=self.ax
            )

        # Color nodes based on role
        node_colors = []
        for node in self.graph.nodes():
            if node == source and node == destination:
                node_colors.append("#9b5de5")       # Start == End (Purple)
            elif node == source:
                node_colors.append("#10b981")       # Start (Emerald Green)
            elif node == destination:
                node_colors.append("#f43f5e")       # Destination (Rose Red)
            elif node == waypoint:
                node_colors.append("#a855f7")       # Waypoint Stop (Violet)
            elif node in path:
                node_colors.append("#93c5fd")       # Intermediate Route Node (Light Blue)
            else:
                node_colors.append("#f1f5f9")       # Default Unvisited Node

        nx.draw_networkx_nodes(
            self.graph, self.positions, ax=self.ax,
            node_color=node_colors, node_size=850,
            edgecolors="#1e293b", linewidths=1.5
        )

        nx.draw_networkx_labels(
            self.graph, self.positions, ax=self.ax,
            font_size=11, font_weight="bold"
        )

        # Edge labels showing distance and traffic status
        edge_labels = {}
        for u, v, data in self.graph.edges(data=True):
            if data.get("blocked", False):
                edge_labels[(u, v)] = "CLOSED"
            else:
                km = data["distance"]
                t = data.get("traffic", 1.0)
                if t > 1.0:
                    edge_labels[(u, v)] = f"{km}km ({t}x)"
                else:
                    edge_labels[(u, v)] = f"{km}km"

        nx.draw_networkx_edge_labels(
            self.graph, self.positions, edge_labels=edge_labels,
            ax=self.ax, font_size=8, rotate=False
        )

        self.ax.set_title(
            f"{self.graph_type.get()} Map  |  Blue = Selected Route  |  "
            "Green/Orange/Red = Clear/Moderate/Heavy Traffic  |  Dashed = Closed Road",
            fontsize=10, fontweight="bold"
        )
        self.ax.axis("off")
        self.figure.tight_layout()
        self.canvas.draw_idle()

    def reset_graph(self):
        """Restore initial selections and default map."""
        self.graph_type.set("Random")
        self.route_mode.set(ROUTE_MODES[0])
        self.source_var.set("A")
        self.waypoint_var.set("None")
        self.destination_var.set("L")
        self.last_path = []

        self.graph, self.positions = generate_graph("Random", seed=42)
        self.result_var.set("Reset complete. Map restored to default clear conditions.")
        self.draw_graph()


# ============================================================
# MAIN PROGRAM
# ============================================================

if __name__ == "__main__":
    root = tk.Tk()
    app = ShortestPathApp(root)
    root.mainloop()