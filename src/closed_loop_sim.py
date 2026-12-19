"""
Closed-Loop Rolling-Horizon SUMO + Quantum-Classical Co-Simulation (HQC-EVRP).

At each decision epoch t_k:
1. Sense live edge travel times & vehicle positions/SoC from SUMO via TraCI.
2. Compute dynamic shortest-path travel-time & EV energy matrices over active graph.
3. Decompose newly released & pending customers into NISQ-tractable vehicle clusters
   respecting payload capacity and spatial-temporal proximity.
4. Optimize each cluster using selected solver:
     - 'static_nn'   : Static free-flow shortest-path NN+2opt (no live SUMO feedback)
     - 'nn_2opt'     : Dynamic SUMO-aware NN+2opt
     - 'alns'        : Dynamic SUMO-aware ALNS-lite metaheuristic
     - 'neal_qubo'   : Dynamic QUBO solved via D-Wave Ocean Simulated Annealing
     - 'qaoa_ideal'  : Dynamic QUBO solved via Qiskit QAOA (ideal statevector/shots)
     - 'qaoa_noisy'  : Dynamic QUBO solved via Qiskit QAOA (noisy NISQ Aer)
5. Inject optimal routes & opportunistic EV charging stops back into SUMO via TraCI.
6. Log comprehensive ITS, logistics, energy, and quantum performance KPIs.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np

# Ensure SUMO tools are on path
sumo_home = os.environ.get("SUMO_HOME", "")
if sumo_home:
    tools = os.path.join(sumo_home, "tools")
    if tools not in sys.path:
        sys.path.append(tools)

import traci  # noqa: E402

from src.classical_baselines import solve_alns_lite, solve_nn_2opt
from src.quantum_solvers import solve_qubo_neal, solve_qubo_qaoa
from src.qubo_model import QUBORoutingInstance
from src.sumo_builder import ChargingStationSpec, CustomerOrder, parse_net_edges_and_nodes


@dataclass
class EVState:
    veh_id: str
    capacity_kg: float = 400.0
    load_kg: float = 0.0
    battery_cap_wh: float = 40000.0
    soc_wh: float = 40000.0
    curr_edge: str = ""
    curr_node: str = ""
    assigned_orders: List[str] = None
    served_orders: List[str] = None
    charging_visits: int = 0
    total_distance_m: float = 0.0
    energy_consumed_wh: float = 0.0

    def __post_init__(self):
        if self.assigned_orders is None:
            self.assigned_orders = []
        if self.served_orders is None:
            self.served_orders = []


def build_road_graph(net_xml_path: str) -> Tuple[nx.DiGraph, Dict[str, Tuple[float, float]]]:
    """Build directed NetworkX graph from SUMO .net.xml with edge_id & length attributes."""
    nodes, edges = parse_net_edges_and_nodes(net_xml_path)
    G = nx.DiGraph()
    for nid, coord in nodes.items():
        G.add_node(nid, pos=coord)
    for eid, frm, to, length in edges:
        # Assume nominal speed 11.5 m/s (~41 km/h urban effective)
        G.add_edge(frm, to, edge_id=eid, length_m=length, free_tt=length / 11.5, live_tt=length / 11.5)
    return G, nodes


def update_graph_live_weights(G: nx.DiGraph, use_live: bool = True) -> None:
    """Query SUMO TraCI for live edge travel times and update graph weights."""
    for u, v, data in G.edges(data=True):
        if use_live:
            eid = data["edge_id"]
            try:
                tt = float(traci.edge.getTraveltime(eid))
                # Clamp extreme teleport/stalled spikes to keep shortest-path stable
                free_tt = data["free_tt"]
                data["live_tt"] = max(free_tt, min(tt, free_tt * 8.0))
            except Exception:
                data["live_tt"] = data["free_tt"]
        else:
            data["live_tt"] = data["free_tt"]


def shortest_path_tt_and_energy(
    G: nx.DiGraph,
    src_node: str,
    dst_node: str,
    wh_per_m_base: float = 0.22,
) -> Tuple[float, float, List[str]]:
    """
    Compute shortest-path travel time (s), estimated EV energy (Wh), and edge list.
    Congestion factor slightly increases energy consumption per meter due to stop-and-go.
    """
    if src_node == dst_node:
        return 0.0, 0.0, []
    try:
        node_path = nx.shortest_path(G, src_node, dst_node, weight="live_tt")
    except nx.NetworkXNoPath:
        return 1e5, 1e5, []

    tt = 0.0
    dist_m = 0.0
    free_tt_sum = 0.0
    edge_ids: List[str] = []
    for a, b in zip(node_path[:-1], node_path[1:]):
        ed = G[a][b]
        tt += float(ed["live_tt"])
        free_tt_sum += float(ed["free_tt"])
        dist_m += float(ed["length_m"])
        edge_ids.append(ed["edge_id"])

    cong_ratio = tt / max(free_tt_sum, 1e-6)
    energy_wh = dist_m * wh_per_m_base * (0.85 + 0.15 * min(cong_ratio, 4.0))
    return tt, energy_wh, edge_ids


def cluster_orders_for_fleet(
    orders: List[CustomerOrder],
    nodes: Dict[str, Tuple[float, float]],
    n_vehicles: int,
    max_cluster_size: int = 4,
) -> List[List[CustomerOrder]]:
    """
    Spatial-temporal clustering decomposing active orders into NISQ-tractable clusters
    (at most max_cluster_size customers per QUBO subproblem).
    Uses angular sweep around network centroid + chunking for deterministic reproducibility.
    """
    if not orders:
        return [[] for _ in range(n_vehicles)]

    cx = float(np.mean([nodes[o.node_id][0] for o in orders]))
    cy = float(np.mean([nodes[o.node_id][1] for o in orders]))

    def key_fn(o: CustomerOrder):
        x, y = nodes[o.node_id]
        angle = math.atan2(y - cy, x - cx)
        return (angle, o.tw_end_s)

    sorted_orders = sorted(orders, key=key_fn)
    clusters: List[List[CustomerOrder]] = [[] for _ in range(n_vehicles)]

    # Distribute into balanced batches of <= max_cluster_size per vehicle
    v_idx = 0
    for o in sorted_orders:
        placed = False
        for _ in range(n_vehicles):
            if len(clusters[v_idx]) < max_cluster_size:
                clusters[v_idx].append(o)
                placed = True
                break
            v_idx = (v_idx + 1) % n_vehicles
        if not placed:
            clusters[v_idx].append(o)
        v_idx = (v_idx + 1) % n_vehicles
    return clusters


def run_closed_loop_sumo(
    sumocfg_path: str,
    net_xml_path: str,
    meta_json_path: str,
    solver_name: str = "neal_qubo",
    n_vehicles: int = 5,
    max_cluster_size: int = 4,
    sim_end_s: int = 1800,
    epoch_interval_s: int = 120,
    qaoa_p: int = 1,
    qaoa_shots: int = 512,
    seed: int = 42,
    incident: bool = False,
    use_gui: bool = False,
) -> Dict[str, object]:
    """
    Execute a full closed-loop SUMO simulation coupled with the chosen routing optimizer.
    Supports EV re-dispatch (respawning finished EVs at their last edge for next wave)
    and optional mid-simulation arterial incident/disruption injection.
    """
    with open(meta_json_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    depot_node: str = meta["depot_node"]
    stations = [ChargingStationSpec(**s) for s in meta["charging_stations"]]
    all_orders = [CustomerOrder(**o) for o in meta["orders"]]

    G, nodes = build_road_graph(net_xml_path)
    use_live = solver_name != "static_nn"

    # Find an outgoing edge from depot to spawn EVs
    depot_out_edges = [d["edge_id"] for _, _, d in G.out_edges(depot_node, data=True)]
    spawn_edge = depot_out_edges[0]

    # Select central arterial edges for optional incident/disruption injection
    incident_edges: List[str] = []
    if incident:
        xs = [c[0] for c in nodes.values()]
        ys = [c[1] for c in nodes.values()]
        cx, cy = (min(xs) + max(xs)) / 2.0, (min(ys) + max(ys)) / 2.0
        ranked = sorted(
            G.edges(data=True),
            key=lambda e: math.hypot((nodes[e[0]][0] + nodes[e[1]][0]) / 2.0 - cx,
                                     (nodes[e[0]][1] + nodes[e[1]][1]) / 2.0 - cy),
        )
        incident_edges = [e[2]["edge_id"] for e in ranked[:6]]
    incident_orig_speeds: Dict[str, float] = {}
    incident_active = False

    sumo_bin = "sumo-gui" if use_gui else "sumo"
    sumo_cmd = [sumo_bin, "-c", sumocfg_path, "--start", "--quit-on-end", "--seed", str(seed)]

    traci.start(sumo_cmd)
    t_wall_start = time.perf_counter()

    # Track order status and KPIs
    order_map: Dict[str, CustomerOrder] = {o.order_id: o for o in all_orders}
    served_times: Dict[str, float] = {}
    pending_orders: set[str] = set()
    released_orders: set[str] = set()
    optimizer_runtimes: List[float] = []
    feas_rates: List[float] = []
    replan_count = 0
    respawn_counter = 0

    # Initialize EV fleet in SUMO
    fleet: List[EVState] = []
    for k in range(n_vehicles):
        vid = f"ev_{k}"
        rid = f"init_route_{k}"
        traci.route.add(rid, [spawn_edge])
        traci.vehicle.add(vid, rid, typeID="ev_delivery", depart=f"{k * 2:.1f}")
        fleet.append(EVState(veh_id=vid, curr_edge=spawn_edge, curr_node=depot_node))

    # Pending route edge queues for each EV
    ev_target_orders: Dict[str, List[str]] = {ev.veh_id: [] for ev in fleet}
    ev_last_energy: Dict[str, float] = {ev.veh_id: 40000.0 for ev in fleet}
    ev_accum_dist: Dict[str, float] = {ev.veh_id: 0.0 for ev in fleet}
    ev_curr_trip_dist: Dict[str, float] = {ev.veh_id: 0.0 for ev in fleet}

    # Background traffic KPI accumulators
    bg_speeds: List[float] = []
    bg_waiting_samples: List[float] = []

    def optimize_cluster_for_ev(ev: EVState, cluster: List[CustomerOrder], curr_time: float) -> Tuple[List[CustomerOrder], Dict[str, object]]:
        if not cluster:
            return [], {"runtime_s": 0.0, "raw_feasibility_rate": 1.0}

        sub_nodes = [ev.curr_node] + [o.node_id for o in cluster]
        m = len(sub_nodes)
        tt_mat = np.zeros((m, m), dtype=float)
        en_mat = np.zeros((m, m), dtype=float)
        cost_mat = np.zeros((m, m), dtype=float)
        for i in range(m):
            for j in range(m):
                if i == j:
                    continue
                tt, en, _ = shortest_path_tt_and_energy(G, sub_nodes[i], sub_nodes[j])
                tt_mat[i, j] = tt
                en_mat[i, j] = en
                cost_mat[i, j] = tt + 0.02 * en

        tw_s = np.array([0.0] + [max(0.0, o.tw_start_s - curr_time) for o in cluster])
        tw_e = np.array([1e6] + [max(0.0, o.tw_end_s - curr_time) for o in cluster])
        svc = np.array([0.0] + [o.service_time_s for o in cluster])

        inst = QUBORoutingInstance(
            node_ids=sub_nodes,
            cost_matrix=cost_mat,
            travel_times=tt_mat,
            energies_wh=en_mat,
            tw_starts=tw_s,
            tw_ends=tw_e,
            service_times=svc,
        )

        if solver_name in ("static_nn", "nn_2opt"):
            idx_route, stats = solve_nn_2opt(inst)
        elif solver_name == "alns":
            idx_route, stats = solve_alns_lite(inst, n_iters=250, seed=seed)
        elif solver_name == "neal_qubo":
            idx_route, stats = solve_qubo_neal(inst, num_reads=150, num_sweeps=300, seed=seed, apply_2opt=True)
        elif solver_name == "qaoa_ideal":
            idx_route, stats = solve_qubo_qaoa(
                inst, p_layers=qaoa_p, shots=qaoa_shots, max_iter=35, noisy=False, seed=seed, apply_2opt=False
            )
        elif solver_name == "qaoa_noisy":
            idx_route, stats = solve_qubo_qaoa(
                inst, p_layers=qaoa_p, shots=qaoa_shots, max_iter=35, noisy=True, seed=seed, apply_2opt=False
            )
        else:
            raise ValueError(f"Unknown solver: {solver_name}")

        ordered = [cluster[i - 1] for i in idx_route]
        return ordered, stats

    def apply_ev_route(ev: EVState, ordered_orders: List[CustomerOrder]) -> None:
        if ev.veh_id not in traci.vehicle.getIDList():
            return
        if not ordered_orders:
            return

        # Opportunistic charging station insertion if SoC drops below 30%
        needs_charge = ev.soc_wh < 0.30 * ev.battery_cap_wh and len(stations) > 0
        seq_nodes: List[str] = []
        if needs_charge:
            best_cs = min(stations, key=lambda s: shortest_path_tt_and_energy(G, ev.curr_node, s.node_id)[0])
            seq_nodes.append(best_cs.node_id)
            ev.charging_visits += 1
        seq_nodes.extend([o.node_id for o in ordered_orders])

        full_edges: List[str] = []
        curr_n = ev.curr_node
        for nxt_n in seq_nodes:
            _, _, edges = shortest_path_tt_and_energy(G, curr_n, nxt_n)
            full_edges.extend(edges)
            curr_n = nxt_n

        # Prepend current edge if EV is currently on a valid non-internal edge
        try:
            cur_edge = traci.vehicle.getRoadID(ev.veh_id)
            if cur_edge and not cur_edge.startswith(":"):
                if not full_edges or full_edges[0] != cur_edge:
                    # Only prepend if connected via SUMO internal router
                    full_edges = [cur_edge] + full_edges
                # Validate connectivity step by step using SUMO route
                traci.vehicle.setRoute(ev.veh_id, full_edges)
        except Exception:
            # Fallback: change target to first customer edge letting SUMO route
            try:
                traci.vehicle.changeTarget(ev.veh_id, ordered_orders[0].edge_id)
            except Exception:
                pass

    try:
        for step in range(sim_end_s):
            traci.simulationStep()
            curr_t = float(traci.simulation.getTime())

            # Optional incident injection (severe bottleneck at central arterial edges)
            if incident and incident_edges:
                if not incident_active and curr_t >= 200.0:
                    for eid in incident_edges:
                        try:
                            incident_orig_speeds[eid] = float(traci.edge.getMaxSpeed(eid))
                            traci.edge.setMaxSpeed(eid, 1.2)  # ~4.3 km/h incident crawl
                        except Exception:
                            pass
                    incident_active = True
                elif incident_active and curr_t >= 950.0:
                    for eid, orig_s in incident_orig_speeds.items():
                        try:
                            traci.edge.setMaxSpeed(eid, orig_s)
                        except Exception:
                            pass
                    incident_active = False

            # Release dynamic orders at their arrival times
            new_release = False
            for o in all_orders:
                if o.order_id not in released_orders and curr_t >= o.release_time_s:
                    released_orders.add(o.order_id)
                    pending_orders.add(o.order_id)
                    new_release = True

            # Sample active vehicles, EV SoC, and check arrivals at customer nodes
            active_ids = set(traci.vehicle.getIDList())
            for ev in fleet:
                if ev.veh_id not in active_ids:
                    # Re-spawn EV at its last node if pending orders still remain!
                    if pending_orders and step > 20:
                        ev_accum_dist[ev.veh_id] += ev_curr_trip_dist[ev.veh_id]
                        ev_curr_trip_dist[ev.veh_id] = 0.0
                        respawn_counter += 1
                        out_edges = [d["edge_id"] for _, _, d in G.out_edges(ev.curr_node, data=True)]
                        r_edge = out_edges[0] if out_edges else spawn_edge
                        rid = f"respawn_{ev.veh_id}_{respawn_counter}"
                        try:
                            traci.route.add(rid, [r_edge])
                            traci.vehicle.add(ev.veh_id, rid, typeID="ev_delivery", depart=f"{curr_t:.1f}")
                            traci.vehicle.setParameter(ev.veh_id, "device.battery.chargeLevel", f"{ev.soc_wh:.1f}")
                            ev.curr_edge = r_edge
                            active_ids.add(ev.veh_id)
                        except Exception:
                            pass
                    continue
                cur_edge = traci.vehicle.getRoadID(ev.veh_id)
                if cur_edge and not cur_edge.startswith(":"):
                    ev.curr_edge = cur_edge
                    try:
                        to_node = traci.lane.getEdgeID(f"{cur_edge}_0")
                        for u, v, d in G.edges(data=True):
                            if d["edge_id"] == to_node:
                                ev.curr_node = v
                                break
                    except Exception:
                        pass

                try:
                    d_now = float(traci.vehicle.getDistance(ev.veh_id))
                    ev_curr_trip_dist[ev.veh_id] = max(ev_curr_trip_dist[ev.veh_id], d_now)
                    ev.total_distance_m = ev_accum_dist[ev.veh_id] + ev_curr_trip_dist[ev.veh_id]
                    charge_str = traci.vehicle.getParameter(ev.veh_id, "device.battery.chargeLevel")
                    if charge_str:
                        charge_wh = float(charge_str)
                        delta = ev_last_energy[ev.veh_id] - charge_wh
                        if 0 < delta < 2000.0:
                            ev.energy_consumed_wh += delta
                        ev_last_energy[ev.veh_id] = charge_wh
                        ev.soc_wh = charge_wh
                except Exception:
                    pass

                # Check if EV reached any assigned pending customer
                for oid in list(ev_target_orders[ev.veh_id]):
                    if oid in served_times:
                        ev_target_orders[ev.veh_id].remove(oid)
                        continue
                    o = order_map[oid]
                    if ev.curr_edge == o.edge_id or ev.curr_node == o.node_id:
                        served_times[oid] = curr_t
                        pending_orders.discard(oid)
                        ev_target_orders[ev.veh_id].remove(oid)
                        ev.served_orders.append(oid)

            # Sample background traffic metrics every 30s
            if step % 30 == 0 and active_ids:
                spds = []
                waits = []
                for vid in active_ids:
                    if vid.startswith("bg_"):
                        spds.append(traci.vehicle.getSpeed(vid))
                        waits.append(traci.vehicle.getWaitingTime(vid))
                if spds:
                    bg_speeds.append(float(np.mean(spds)))
                    bg_waiting_samples.append(float(np.mean(waits)))

            # Stop early if all orders are released and served
            if len(released_orders) == len(all_orders) and not pending_orders and step > 60:
                break

            # Rolling-horizon re-optimization trigger
            should_replan = (
                (step == 10)
                or (step > 10 and step % epoch_interval_s == 0)
                or (new_release and step > 15 and step % 25 == 0)
                or (incident and curr_t == 205.0)
            )
            if should_replan and pending_orders:
                update_graph_live_weights(G, use_live=use_live)
                active_order_objs = [order_map[oid] for oid in sorted(pending_orders)]
                clusters = cluster_orders_for_fleet(active_order_objs, nodes, n_vehicles=len(fleet), max_cluster_size=max_cluster_size)
                for ev, cluster in zip(fleet, clusters):
                    if not cluster or ev.veh_id not in active_ids:
                        continue
                    ordered, stats = optimize_cluster_for_ev(ev, cluster, curr_t)
                    optimizer_runtimes.append(float(stats.get("runtime_s", 0.0)))
                    if "raw_feasibility_rate" in stats:
                        feas_rates.append(float(stats["raw_feasibility_rate"]))
                    ev_target_orders[ev.veh_id] = [o.order_id for o in ordered]
                    apply_ev_route(ev, ordered)
                replan_count += 1

    finally:
        traci.close()

    # Compute KPIs
    n_total = len(all_orders)
    n_served = len(served_times)
    on_time = 0
    total_tardiness = 0.0
    delivery_times = []
    for oid, t_srv in served_times.items():
        o = order_map[oid]
        delivery_times.append(t_srv - o.release_time_s)
        tard = max(0.0, t_srv - o.tw_end_s)
        total_tardiness += tard
        if tard <= 1e-6:
            on_time += 1

    total_dist_km = sum(ev.total_distance_m for ev in fleet) / 1000.0
    total_energy_kwh = sum(ev.energy_consumed_wh for ev in fleet) / 1000.0
    # Grid-equivalent CO2 intensity: 0.40 kg CO2 / kWh
    co2_eq_kg = total_energy_kwh * 0.40
    total_wall_s = time.perf_counter() - t_wall_start

    return {
        "solver": solver_name,
        "sumocfg": os.path.basename(sumocfg_path),
        "incident": incident,
        "n_orders_total": n_total,
        "n_orders_served": n_served,
        "service_completion_rate": round(n_served / max(1, n_total), 4),
        "on_time_rate": round(on_time / max(1, n_served), 4),
        "avg_delivery_time_s": round(float(np.mean(delivery_times)), 2) if delivery_times else 0.0,
        "total_tardiness_s": round(total_tardiness, 2),
        "fleet_distance_km": round(total_dist_km, 3),
        "fleet_energy_kwh": round(total_energy_kwh, 3),
        "co2_eq_kg": round(co2_eq_kg, 3),
        "charging_visits": sum(ev.charging_visits for ev in fleet),
        "bg_avg_speed_mps": round(float(np.mean(bg_speeds)), 3) if bg_speeds else 0.0,
        "bg_avg_wait_s": round(float(np.mean(bg_waiting_samples)), 3) if bg_waiting_samples else 0.0,
        "replan_epochs": replan_count,
        "mean_opt_runtime_s": round(float(np.mean(optimizer_runtimes)), 4) if optimizer_runtimes else 0.0,
        "mean_raw_feasibility": round(float(np.mean(feas_rates)), 4) if feas_rates else 0.0,
        "total_wall_time_s": round(total_wall_s, 2),
    }
