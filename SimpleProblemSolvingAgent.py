"""
SimpleProblemSolvingAgent.py
Implements a Simple Problem-Solving Agent (SPSA) that can find the best path
    between any two cities on the Romania map using:
        - Greedy Best-First Search
        - A* Search
        - Hill Climbing
        - Simulated Annealing

"""

import math
import random


# ---------------------------------------------------------------------------
# Romania Map Data  (Figure 3.1, AIMA)
# ---------------------------------------------------------------------------

# Adjacency list: {city: {neighbor: distance, ...}, ...}
ROMANIA_MAP = {
    'Arad':       {'Zerind': 75, 'Sibiu': 140, 'Timisoara': 118},
    'Zerind':     {'Arad': 75, 'Oradea': 71},
    'Oradea':     {'Zerind': 71, 'Sibiu': 151},
    'Sibiu':      {'Arad': 140, 'Oradea': 151, 'Fagaras': 99, 'Rimnicu': 80},
    'Timisoara':  {'Arad': 118, 'Lugoj': 111},
    'Lugoj':      {'Timisoara': 111, 'Mehadia': 70},
    'Mehadia':    {'Lugoj': 70, 'Drobeta': 75},
    'Drobeta':    {'Mehadia': 75, 'Craiova': 120},
    'Craiova':    {'Drobeta': 120, 'Rimnicu': 146, 'Pitesti': 138},
    'Rimnicu':    {'Sibiu': 80, 'Craiova': 146, 'Pitesti': 97},
    'Fagaras':    {'Sibiu': 99, 'Bucharest': 211},
    'Pitesti':    {'Rimnicu': 97, 'Craiova': 138, 'Bucharest': 101},
    'Bucharest':  {'Fagaras': 211, 'Pitesti': 101, 'Giurgiu': 90, 'Urziceni': 85},
    'Giurgiu':    {'Bucharest': 90},
    'Urziceni':   {'Bucharest': 85, 'Hirsova': 98, 'Vaslui': 142},
    'Hirsova':    {'Urziceni': 98, 'Eforie': 86},
    'Eforie':     {'Hirsova': 86},
    'Vaslui':     {'Urziceni': 142, 'Iasi': 92},
    'Iasi':       {'Vaslui': 92, 'Neamt': 87},
    'Neamt':      {'Iasi': 87},
}

# Straight-line distances to Bucharest (heuristic, Figure 3.22, AIMA)
STRAIGHT_LINE_TO_BUCHAREST = {
    'Arad':       366,
    'Bucharest':  0,
    'Craiova':    160,
    'Drobeta':    242,
    'Eforie':     161,
    'Fagaras':    176,
    'Giurgiu':    77,
    'Hirsova':    151,
    'Iasi':       226,
    'Lugoj':      244,
    'Mehadia':    241,
    'Neamt':      234,
    'Oradea':     380,
    'Pitesti':    100,
    'Rimnicu':    193,
    'Sibiu':      253,
    'Timisoara':  329,
    'Urziceni':   80,
    'Vaslui':     199,
    'Zerind':     374,
}

# GPS coordinates for each city (used to compute straight-line heuristic
# between arbitrary city pairs)
ROMANIA_LOCATIONS = {
    'Arad':       (91,  492),
    'Bucharest':  (400, 327),
    'Craiova':    (253, 288),
    'Drobeta':    (165, 299),
    'Eforie':     (562, 293),
    'Fagaras':    (305, 449),
    'Giurgiu':    (375, 270),
    'Hirsova':    (534, 350),
    'Iasi':       (473, 506),
    'Lugoj':      (165, 379),
    'Mehadia':    (168, 339),
    'Neamt':      (406, 537),
    'Oradea':     (131, 571),
    'Pitesti':    (320, 368),
    'Rimnicu':    (233, 410),
    'Sibiu':      (207, 457),
    'Timisoara':  (94,  410),
    'Urziceni':   (456, 350),
    'Vaslui':     (509, 444),
    'Zerind':     (108, 531),
}


# ---------------------------------------------------------------------------
# Helper: straight-line (Euclidean) heuristic between two arbitrary cities
# ---------------------------------------------------------------------------

def _euclidean_distance(city_a: str, city_b: str) -> float:
    """Return the Euclidean distance between two cities using their map coordinates."""
    x1, y1 = ROMANIA_LOCATIONS[city_a]
    x2, y2 = ROMANIA_LOCATIONS[city_b]
    return math.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)


# ---------------------------------------------------------------------------
# Node class – wraps a state together with path & cost bookkeeping
# ---------------------------------------------------------------------------

class Node:
    """
    Represents a node in the search tree.

    Attributes:
        state   : city name (str)
        parent  : parent Node (or None for root)
        action  : edge taken to reach this node (unused here, kept for AIMA compat.)
        path_cost : cumulative cost from root to this node
    """

    def __init__(self, state: str, parent=None, action=None, path_cost: float = 0.0):
        self.state = state
        self.parent = parent
        self.action = action
        self.path_cost = path_cost

    # Allow nodes to be compared by cost (used in priority queues)
    def __lt__(self, other):
        return self.path_cost < other.path_cost

    def path(self) -> list:
        """Return list of states from root to this node."""
        node, cities = self, []
        while node:
            cities.append(node.state)
            node = node.parent
        return list(reversed(cities))

    def path_cost_total(self) -> float:
        return self.path_cost


# ---------------------------------------------------------------------------
# Priority Queue (min-heap) for informed search
# ---------------------------------------------------------------------------

import heapq


class PriorityQueue:
    """Min-heap priority queue storing (priority, node) pairs."""

    def __init__(self):
        self._heap = []
        self._counter = 0          # tie-breaker

    def push(self, item, priority: float):
        heapq.heappush(self._heap, (priority, self._counter, item))
        self._counter += 1

    def pop(self):
        _, _, item = heapq.heappop(self._heap)
        return item

    def __len__(self):
        return len(self._heap)

    def is_empty(self) -> bool:
        return len(self._heap) == 0


# ---------------------------------------------------------------------------
# SimpleProblemSolvingAgent class
# ---------------------------------------------------------------------------

class SimpleProblemSolvingAgent:
    """
    A Simple Problem-Solving Agent (SPSA) for the Romania map problem.

    The agent is initialised with the Romania road map and city coordinate
    data.  Given any (origin, destination) pair it can find a path using:
        1. Greedy Best-First Search
        2. A* Search
        3. Hill Climbing
        4. Simulated Annealing

    References
    ----------
    Russell & Norvig, AIMA 4th Ed.:
        - Section 3.1-3.2  (Agent & Problem formulation)
        - Figure 3.7       (Best-First Search)
        - Section 3.5.2    (A* Search)
        - Figure 4.2       (Hill Climbing)
        - Figure 4.5       (Simulated Annealing)
    """

    def __init__(self, graph: dict = None, locations: dict = None):
        """
        Parameters
        ----------
        graph     : adjacency dict  {city: {neighbor: cost, ...}, ...}
        locations : coordinate dict {city: (x, y), ...}
        """
        self.graph = graph if graph is not None else ROMANIA_MAP
        self.locations = locations if locations is not None else ROMANIA_LOCATIONS

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _heuristic(self, city: str, goal: str) -> float:
        """
        Straight-line (Euclidean) distance heuristic h(n).
        Admissible because it never overestimates the actual road distance.
        """
        return _euclidean_distance(city, goal)

    def _neighbours(self, city: str) -> dict:
        """Return the neighbour dict for *city*."""
        return self.graph.get(city, {})

    def _path_cost(self, path: list) -> int:
        """Compute the total road cost of a city path."""
        total = 0
        for i in range(len(path) - 1):
            total += self.graph[path[i]][path[i + 1]]
        return total

    # ------------------------------------------------------------------
    # 1. Greedy Best-First Search  (Figure 3.7, AIMA – f(n) = h(n))
    # ------------------------------------------------------------------

    def greedy_best_first_search(self, origin: str, destination: str):
        """
        Greedy Best-First Search: expands the node with the smallest h(n).

        Returns
        -------
        (path: list[str], cost: int)  or  (None, None) if no path exists.
        """
        start_node = Node(state=origin, path_cost=0)
        frontier = PriorityQueue()
        frontier.push(start_node, self._heuristic(origin, destination))
        explored = set()

        while not frontier.is_empty():
            node = frontier.pop()

            if node.state == destination:
                path = node.path()
                return path, self._path_cost(path)

            if node.state in explored:
                continue
            explored.add(node.state)

            for neighbour, step_cost in self._neighbours(node.state).items():
                if neighbour not in explored:
                    child = Node(
                        state=neighbour,
                        parent=node,
                        path_cost=node.path_cost + step_cost
                    )
                    frontier.push(child, self._heuristic(neighbour, destination))

        return None, None   # no path found

    # ------------------------------------------------------------------
    # 2. A* Search  (Section 3.5.2, AIMA – f(n) = g(n) + h(n))
    # ------------------------------------------------------------------

    def astar_search(self, origin: str, destination: str):
        """
        A* Search: expands the node with the smallest f(n) = g(n) + h(n).

        Returns
        -------
        (path: list[str], cost: int)  or  (None, None) if no path exists.
        """
        start_node = Node(state=origin, path_cost=0)
        h0 = self._heuristic(origin, destination)
        frontier = PriorityQueue()
        frontier.push(start_node, h0)

        # best_g[city] = lowest g-cost seen so far
        best_g = {origin: 0}
        explored = set()

        while not frontier.is_empty():
            node = frontier.pop()

            if node.state == destination:
                path = node.path()
                return path, self._path_cost(path)

            if node.state in explored:
                continue
            explored.add(node.state)

            for neighbour, step_cost in self._neighbours(node.state).items():
                new_g = node.path_cost + step_cost
                if neighbour not in explored and new_g < best_g.get(neighbour, float('inf')):
                    best_g[neighbour] = new_g
                    f = new_g + self._heuristic(neighbour, destination)
                    child = Node(
                        state=neighbour,
                        parent=node,
                        path_cost=new_g
                    )
                    frontier.push(child, f)

        return None, None

    # ------------------------------------------------------------------
    # 3. Hill Climbing  (Figure 4.2, AIMA)
    # ------------------------------------------------------------------

    def hill_climbing(self, origin: str, destination: str):
        """
        Hill Climbing (steepest-ascent / greedy local search).

        At each step move to the neighbour that minimises h(n) (distance to
        goal).  The algorithm may get stuck at a local minimum.

        Returns
        -------
        (path: list[str], cost: int)  or  (None, None) if stuck.
        """
        current = origin
        path = [current]
        visited = {current}

        while current != destination:
            neighbours = self._neighbours(current)

            # Find the neighbour with the smallest heuristic value (not yet visited)
            best_neighbour = None
            best_h = float('inf')

            for neighbour in neighbours:
                if neighbour not in visited:
                    h = self._heuristic(neighbour, destination)
                    if h < best_h:
                        best_h = h
                        best_neighbour = neighbour

            # If no unvisited neighbour is better (local minimum / plateau), stop
            if best_neighbour is None or best_h >= self._heuristic(current, destination):
                # Stuck – no improvement possible
                break

            current = best_neighbour
            path.append(current)
            visited.add(current)

        if current == destination:
            return path, self._path_cost(path)
        return None, None

    # ------------------------------------------------------------------
    # 4. Simulated Annealing  (Figure 4.5, AIMA)
    # ------------------------------------------------------------------

    def simulated_annealing(self, origin: str, destination: str,
                             initial_temp: float = 100.0,
                             cooling_rate: float = 0.995,
                             min_temp: float = 0.01,
                             max_steps: int = 10000):
        """
        Simulated Annealing search.

        Explores the state space by occasionally accepting worse moves with a
        probability that decreases as the 'temperature' cools.  Uses an
        exponential cooling schedule:  T(t) = T0 * r^t.

        Returns
        -------
        (path: list[str], cost: int)  or  (None, None) if destination not reached.
        """
        current = origin
        path = [current]
        visited = {current}

        temperature = initial_temp
        step = 0

        while current != destination and temperature > min_temp and step < max_steps:
            neighbours = [n for n in self._neighbours(current) if n not in visited]

            if not neighbours:
                break   # dead end

            # Pick a random neighbour
            next_city = random.choice(neighbours)

            # Energy = heuristic distance to goal (lower is better)
            delta_e = self._heuristic(current, destination) - self._heuristic(next_city, destination)

            # Accept if improvement, or with probability e^(delta_e / T) if worse
            if delta_e > 0 or random.random() < math.exp(delta_e / temperature):
                current = next_city
                path.append(current)
                visited.add(current)

            # Cool down
            temperature *= cooling_rate
            step += 1

        if current == destination:
            return path, self._path_cost(path)
        return None, None

    # ------------------------------------------------------------------
    # Public interface: solve() runs all four algorithms
    # ------------------------------------------------------------------

    def solve(self, origin: str, destination: str) -> dict:
        """
        Run all four search algorithms and return a dict of results.

        Returns
        -------
        {
            'Greedy Best-First Search': (path, cost),
            'A* Search':                (path, cost),
            'Hill Climbing Search':     (path, cost),
            'Simulated Annealing Search': (path, cost),
        }
        """
        results = {
            'Greedy Best-First Search':    self.greedy_best_first_search(origin, destination),
            'A* Search':                   self.astar_search(origin, destination),
            'Hill Climbing Search':        self.hill_climbing(origin, destination),
            'Simulated Annealing Search':  self.simulated_annealing(origin, destination),
        }
        return results