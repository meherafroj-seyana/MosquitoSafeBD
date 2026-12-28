import heapq
import os
import time
from collections import deque
from dataclasses import dataclass, field

import pandas as pd
from constraint import Problem

from data_generator import N_AREAS, astar_heuristic, build_road_graph
from storage import load_hospitals

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
N_WARDS = N_AREAS

SPRAY_MIN_PER_WARD = 15
DEFAULT_SPRAY_BUDGET = 120
DEFAULT_MAX_DEPTH = 8
RISK_WEIGHTS = {"Low": 0, "Medium": 1, "High": 3}


def load_graph(data_dir=DATA_DIR):
    nodes = pd.read_csv(os.path.join(data_dir, "graph_nodes.csv"))
    edges = pd.read_csv(os.path.join(data_dir, "graph_edges.csv"))
    return build_road_graph(nodes, edges)


@dataclass
class SearchResult:
    path: list
    cost: float
    nodes_expanded: int
    runtime_ms: float
    algorithm: str
    found: bool = True


def _path_cost(G, path):
    return sum(G[a][b]["travel_time"] for a, b in zip(path, path[1:]))


def _reconstruct(parent, goal):
    path = [goal]
    while parent[path[-1]] is not None:
        path.append(parent[path[-1]])
    return path[::-1]


def astar(G, start, goal, heuristic=None, name="A*"):
    h = heuristic or astar_heuristic(G)
    t0 = time.perf_counter()
    g = {start: 0.0}
    parent = {start: None}
    frontier = [(h(start, goal), 0, start)]
    closed = set()
    counter = 0
    while frontier:
        _, _, u = heapq.heappop(frontier)
        if u in closed:
            continue
        closed.add(u)
        if u == goal:
            path = _reconstruct(parent, goal)
            return SearchResult(path, round(g[goal], 2), len(closed),
                                (time.perf_counter() - t0) * 1000, name)
        for v in G.neighbors(u):
            new_g = g[u] + G[u][v]["travel_time"]
            if v not in g or new_g < g[v]:
                g[v] = new_g
                parent[v] = u
                counter += 1
                heapq.heappush(frontier, (new_g + h(v, goal), counter, v))
    return SearchResult([], float("inf"), len(closed),
                        (time.perf_counter() - t0) * 1000, name, found=False)


def dijkstra(G, start, goal):
    return astar(G, start, goal, heuristic=lambda u, v: 0.0, name="Dijkstra")


def bfs(G, start, goal):
    t0 = time.perf_counter()
    parent = {start: None}
    queue = deque([start])
    expanded = 0
    while queue:
        u = queue.popleft()
        expanded += 1
        if u == goal:
            path = _reconstruct(parent, goal)
            return SearchResult(path, round(_path_cost(G, path), 2), expanded,
                                (time.perf_counter() - t0) * 1000, "BFS")
        for v in G.neighbors(u):
            if v not in parent:
                parent[v] = u
                queue.append(v)
    return SearchResult([], float("inf"), expanded,
                        (time.perf_counter() - t0) * 1000, "BFS", found=False)


def feasible_hospitals(hospitals, require_specialist=True):
    beds = dict(zip(hospitals["Hospital_ID"], hospitals["Available_Beds"]))
    spec = dict(zip(hospitals["Hospital_ID"], hospitals["Has_Specialist"]))

    problem = Problem()
    problem.addVariable("hospital", list(beds))
    problem.addConstraint(lambda h: beds[h] > 0, ["hospital"])
    if require_specialist:
        problem.addConstraint(lambda h: bool(spec[h]), ["hospital"])
    return sorted(s["hospital"] for s in problem.getSolutions())


@dataclass
class HospitalRoute:
    hospital_id: str
    hospital_name: str
    path: list
    path_names: list
    travel_time: float
    relaxed: bool
    nodes_expanded: int
    candidates: list = field(default_factory=list)


def route_to_hospital(start_node, G=None, hospitals=None, data_dir=DATA_DIR):
    G = G if G is not None else load_graph(data_dir)
    hospitals = hospitals if hospitals is not None else load_hospitals(data_dir)
    if start_node not in G:
        raise KeyError(f"Unknown start node {start_node}")

    relaxed = False
    ids = feasible_hospitals(hospitals, require_specialist=True)
    if not ids:
        relaxed = True
        ids = feasible_hospitals(hospitals, require_specialist=False)
    if not ids:
        return None

    node_of = dict(zip(hospitals["Hospital_ID"], hospitals["Graph_Node"]))
    name_of = dict(zip(hospitals["Hospital_ID"], hospitals["Name"]))
    results = {hid: astar(G, start_node, int(node_of[hid])) for hid in ids}
    best = min(results, key=lambda hid: results[hid].cost)
    r = results[best]
    return HospitalRoute(
        hospital_id=best,
        hospital_name=name_of[best],
        path=r.path,
        path_names=[G.nodes[n]["name"] for n in r.path],
        travel_time=r.cost,
        relaxed=relaxed,
        nodes_expanded=sum(x.nodes_expanded for x in results.values()),
        candidates=sorted(((hid, x.cost) for hid, x in results.items()), key=lambda t: t[1]),
    )


def ward_risk_from_zones(zone_risk):
    w = zone_risk.assign(score=zone_risk["risk_level"].map(RISK_WEIGHTS).fillna(0))
    risk = w.groupby("Ward_Node")["score"].sum().to_dict()
    return {int(k): float(v) for k, v in risk.items()}


@dataclass
class SprayPlan:
    path: list
    path_names: list
    sprayed: list
    risk_covered: float
    cost: float
    budget: float
    paths_checked: int
    runtime_ms: float
    algorithm: str


def _spray_cost(G, path, ward_risk):
    travel = _path_cost(G, path)
    sprayed = {n for n in path if ward_risk.get(n, 0) > 0}
    return travel + SPRAY_MIN_PER_WARD * len(sprayed)


def plan_spray_route(start_node, ward_risk, budget=DEFAULT_SPRAY_BUDGET,
                     max_depth=DEFAULT_MAX_DEPTH, G=None, data_dir=DATA_DIR):
    G = G if G is not None else load_graph(data_dir)
    t0 = time.perf_counter()
    spray = SPRAY_MIN_PER_WARD

    def node_risk(n):
        return ward_risk.get(n, 0.0)

    start_risk = node_risk(start_node)
    start_cost = spray if start_risk > 0 else 0.0
    best = {"risk": -1.0, "cost": 0.0, "path": [start_node]}
    checked = 0

    def dfs(path, visited, risk, cost):
        nonlocal checked
        checked += 1
        if risk > best["risk"] or (risk == best["risk"] and cost < best["cost"]):
            best.update(risk=risk, cost=cost, path=list(path))
        if len(path) - 1 >= max_depth:
            return
        u = path[-1]
        for v in G.neighbors(u):
            if v in visited:
                continue
            r = node_risk(v)
            c = cost + G[u][v]["travel_time"] + (spray if r > 0 else 0)
            if c > budget:
                continue
            path.append(v)
            visited.add(v)
            dfs(path, visited, risk + r, c)
            path.pop()
            visited.remove(v)

    if start_cost <= budget:
        dfs([start_node], {start_node}, start_risk, start_cost)
    else:
        best.update(risk=0.0, cost=0.0)

    path = best["path"]
    return SprayPlan(
        path=path,
        path_names=[G.nodes[n]["name"] for n in path],
        sprayed=[n for n in path if node_risk(n) > 0] if start_cost <= budget else [],
        risk_covered=round(best["risk"], 2),
        cost=round(best["cost"], 2),
        budget=budget,
        paths_checked=checked,
        runtime_ms=(time.perf_counter() - t0) * 1000,
        algorithm="Path enumeration",
    )


def greedy_spray_route(start_node, ward_risk, budget=DEFAULT_SPRAY_BUDGET,
                       G=None, data_dir=DATA_DIR):
    G = G if G is not None else load_graph(data_dir)
    t0 = time.perf_counter()
    risky = {n for n, r in ward_risk.items() if r > 0}

    route = [start_node]
    sprayed = []
    cost = 0.0
    if start_node in risky:
        if SPRAY_MIN_PER_WARD <= budget:
            sprayed.append(start_node)
            cost += SPRAY_MIN_PER_WARD
    checked = 0
    while True:
        u = route[-1]
        options = []
        for target in risky - set(sprayed):
            r = dijkstra(G, u, target)
            checked += 1
            new_wards = [n for n in r.path[1:] if n in risky and n not in sprayed]
            if target not in new_wards:
                continue
            extra = r.cost + SPRAY_MIN_PER_WARD * len(set(new_wards))
            if cost + extra <= budget:
                options.append((r.cost, target, r.path, extra))
        if not options:
            break
        _, _, leg, extra = min(options)
        for n in leg[1:]:
            if n in risky and n not in sprayed:
                sprayed.append(n)
        route.extend(leg[1:])
        cost += extra

    return SprayPlan(
        path=route,
        path_names=[G.nodes[n]["name"] for n in route],
        sprayed=sprayed,
        risk_covered=round(sum(ward_risk[n] for n in sprayed), 2),
        cost=round(cost, 2),
        budget=budget,
        paths_checked=checked,
        runtime_ms=(time.perf_counter() - t0) * 1000,
        algorithm="Greedy nearest-risk",
    )


if __name__ == "__main__":
    from ai_models import get_models

    G = load_graph()
    hospitals = load_hospitals()
    print("Strict CSP feasible: ", feasible_hospitals(hospitals, True))
    print("Relaxed CSP feasible:", feasible_hospitals(hospitals, False))

    start = 22
    r = route_to_hospital(start, G, hospitals)
    print(f"\nPatient in {G.nodes[start]['name']} -> {r.hospital_name}")
    print(f"  path: {' -> '.join(r.path_names)}  ({r.travel_time} min, relaxed={r.relaxed})")
    print(f"  candidates: {r.candidates}")

    goal = N_WARDS + 3
    print(f"\nA* vs Dijkstra vs BFS ({G.nodes[start]['name']} -> {G.nodes[goal]['name']}):")
    for fn in (astar, dijkstra, bfs):
        s = fn(G, start, goal)
        print(f"  {s.algorithm:<9} cost={s.cost:<7} expanded={s.nodes_expanded:<3} path={s.path}")

    risk = ward_risk_from_zones(get_models().risk_zones())
    print("\nWard risk:", {G.nodes[k]['name']: v for k, v in sorted(risk.items(), key=lambda t: -t[1])})
    depot = 9
    for plan in (plan_spray_route(depot, risk, G=G), greedy_spray_route(depot, risk, G=G)):
        print(f"\n{plan.algorithm} from {G.nodes[depot]['name']}, budget {plan.budget} min:")
        print(f"  route: {' -> '.join(plan.path_names)}")
        print(f"  risk covered={plan.risk_covered}  cost={plan.cost} min  "
              f"checked={plan.paths_checked}  {plan.runtime_ms:.1f} ms")
