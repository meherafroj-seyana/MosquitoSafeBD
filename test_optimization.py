import networkx as nx
import numpy as np
import pytest

from optimization import (N_WARDS, SPRAY_MIN_PER_WARD, astar, bfs, dijkstra,
                          feasible_hospitals, greedy_spray_route,
                          plan_spray_route, route_to_hospital,
                          ward_risk_from_zones)


def test_strict_csp_on_generated_data(hospitals):
    ids = feasible_hospitals(hospitals, require_specialist=True)
    assert "H4" not in ids and "H5" not in ids
    assert "H5" in feasible_hospitals(hospitals, require_specialist=False)


def test_csp_never_returns_full_hospital(hospitals, graph):
    rng = np.random.default_rng(1)
    for _ in range(100):
        h = hospitals.copy()
        h["Available_Beds"] = rng.integers(0, 3, len(h))
        h["Has_Specialist"] = rng.random(len(h)) < 0.5
        beds = dict(zip(h["Hospital_ID"], h["Available_Beds"]))
        for strict in (True, False):
            for hid in feasible_hospitals(h, require_specialist=strict):
                assert beds[hid] > 0
        r = route_to_hospital(int(rng.integers(0, 20)), graph, h)
        if r is not None:
            assert beds[r.hospital_id] > 0


def test_relaxed_pass_when_no_specialist(hospitals, graph):
    h = hospitals.copy()
    h["Has_Specialist"] = False
    r = route_to_hospital(0, graph, h)
    assert r is not None and r.relaxed


def test_strict_result_is_not_relaxed(hospitals, graph):
    r = route_to_hospital(0, graph, hospitals)
    assert not r.relaxed
    assert hospitals.set_index("Hospital_ID").loc[r.hospital_id, "Has_Specialist"]


def test_no_beds_anywhere_returns_none(hospitals, graph):
    h = hospitals.copy()
    h["Available_Beds"] = 0
    assert route_to_hospital(0, graph, h) is None


def test_route_picks_fastest_feasible_hospital(hospitals, graph):
    for start in range(N_WARDS):
        r = route_to_hospital(start, graph, hospitals)
        assert r.travel_time == min(t for _, t in r.candidates)


def test_route_is_a_real_path(hospitals, graph):
    node_of = dict(zip(hospitals["Hospital_ID"], hospitals["Graph_Node"]))
    for start in range(N_WARDS):
        r = route_to_hospital(start, graph, hospitals)
        assert r.path[0] == start and r.path[-1] == node_of[r.hospital_id]
        assert all(graph.has_edge(a, b) for a, b in zip(r.path, r.path[1:]))
        cost = sum(graph[a][b]["travel_time"] for a, b in zip(r.path, r.path[1:]))
        assert r.travel_time == pytest.approx(cost, abs=0.01)


def test_unknown_start_node_raises(hospitals, graph):
    with pytest.raises(KeyError):
        route_to_hospital(999, graph, hospitals)


def test_astar_equals_dijkstra_all_pairs(graph):
    for s in graph.nodes:
        for t in graph.nodes:
            a, d = astar(graph, s, t), dijkstra(graph, s, t)
            ref = nx.shortest_path_length(graph, s, t, weight="travel_time")
            assert a.cost == pytest.approx(d.cost, abs=0.01)
            assert a.cost == pytest.approx(ref, abs=0.01)


def test_astar_expands_no_more_than_dijkstra(graph):
    total_a = total_d = 0
    for s in graph.nodes:
        for t in graph.nodes:
            total_a += astar(graph, s, t).nodes_expanded
            total_d += dijkstra(graph, s, t).nodes_expanded
    assert total_a <= total_d


def test_bfs_never_beats_astar_on_time(graph):
    for s in graph.nodes:
        for t in graph.nodes:
            assert bfs(graph, s, t).cost >= astar(graph, s, t).cost - 0.01


def test_start_equals_goal(graph):
    r = astar(graph, 5, 5)
    assert r.path == [5] and r.cost == 0


@pytest.fixture(scope="module")
def ward_risk(models):
    return ward_risk_from_zones(models.risk_zones())


def _check_plan(plan, graph, ward_risk, budget):
    assert plan.cost <= budget + 1e-9
    assert all(graph.has_edge(a, b) for a, b in zip(plan.path, plan.path[1:]))
    travel = sum(graph[a][b]["travel_time"] for a, b in zip(plan.path, plan.path[1:]))
    assert plan.cost == pytest.approx(travel + SPRAY_MIN_PER_WARD * len(plan.sprayed), abs=0.05)
    assert plan.risk_covered == pytest.approx(sum(ward_risk[n] for n in plan.sprayed))


@pytest.mark.parametrize("budget", [0, 10, 30, 60, 120, 200])
@pytest.mark.parametrize("start", [0, 3, 7, 13])
def test_spray_route_within_budget(graph, ward_risk, budget, start):
    plan = plan_spray_route(start, ward_risk, budget=budget, G=graph)
    _check_plan(plan, graph, ward_risk, budget)
    assert len(plan.path) == len(set(plan.path))
    greedy = greedy_spray_route(start, ward_risk, budget=budget, G=graph)
    _check_plan(greedy, graph, ward_risk, budget)


def test_zero_budget_sprays_nothing(graph, ward_risk):
    plan = plan_spray_route(0, ward_risk, budget=0, G=graph)
    assert plan.risk_covered == 0 and plan.sprayed == []


def test_more_budget_never_covers_less(graph, ward_risk):
    covered = [plan_spray_route(0, ward_risk, budget=b, G=graph).risk_covered
               for b in (30, 60, 90, 120, 150)]
    assert covered == sorted(covered)


def test_no_risk_means_no_spraying(graph):
    plan = plan_spray_route(0, {n: 0 for n in range(N_WARDS)}, budget=120, G=graph)
    assert plan.risk_covered == 0 and plan.sprayed == []
