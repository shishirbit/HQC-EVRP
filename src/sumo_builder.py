"""
SUMO Scenario Builder for Dynamic EV Urban Freight Routing (HQC-EVRP).

Generates:
1. Tier-1: 5x5 signalized urban grid (exactness & ablation studies).
2. Charging station definitions (.add.xml) with realistic fast-charging power.
3. Background traffic (.rou.xml) at Low (40%), Moderate (70%), and Congested (95%)
   saturation levels, plus optional incident/lane-closure scenarios.
4. Electric delivery van fleet (BatteryDevice + emissionClass) and dynamic
   customer order sets with time windows and payload demands.
"""

from __future__ import annotations

import json
import math
import os
import random
import xml.etree.ElementTree as ET
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Tuple


@dataclass
class CustomerOrder:
    order_id: str
    node_id: str
    edge_id: str
    demand_kg: float
    tw_start_s: float
    tw_end_s: float
    service_time_s: float
    release_time_s: float


@dataclass
class ChargingStationSpec:
    station_id: str
    edge_id: str
    lane_id: str
    node_id: str
    power_w: float = 50000.0  # 50 kW DC fast charger
    efficiency: float = 0.90


def parse_net_edges_and_nodes(net_xml_path: str) -> Tuple[Dict[str, Tuple[float, float]], List[Tuple[str, str, str, float]]]:
    """
    Parse SUMO .net.xml to extract junction coordinates and valid internal-free road edges.
    Returns:
        nodes: {junction_id: (x, y)}
        edges: [(edge_id, from_node, to_node, length_m)]
    """
    tree = ET.parse(net_xml_path)
    root = tree.getroot()

    nodes: Dict[str, Tuple[float, float]] = {}
    for j in root.findall("junction"):
        j_type = j.get("type", "")
        if j_type == "internal":
            continue
        jid = j.get("id")
        if jid is not None:
            nodes[jid] = (float(j.get("x", "0")), float(j.get("y", "0")))

    edges: List[Tuple[str, str, str, float]] = []
    for e in root.findall("edge"):
        eid = e.get("id", "")
        if eid.startswith(":") or e.get("function") == "internal":
            continue
        frm = e.get("from", "")
        to = e.get("to", "")
        lanes = e.findall("lane")
        if not lanes or frm not in nodes or to not in nodes:
            continue
        length = float(lanes[0].get("length", "100.0"))
        edges.append((eid, frm, to, length))

    return nodes, edges


def build_charging_stations_xml(
    net_xml_path: str,
    out_add_xml: str,
    station_nodes: List[str],
    power_w: float = 50000.0,
) -> List[ChargingStationSpec]:
    """Create SUMO .add.xml containing DC fast-charging stations on outgoing edges of station_nodes."""
    _, edges = parse_net_edges_and_nodes(net_xml_path)
    stations: List[ChargingStationSpec] = []

    root = ET.Element("additional")
    used_edges = set()

    for idx, n_id in enumerate(station_nodes):
        cand = [e for e in edges if e[1] == n_id and e[0] not in used_edges and e[3] >= 60.0]
        if not cand:
            cand = [e for e in edges if e[2] == n_id and e[0] not in used_edges and e[3] >= 60.0]
        if not cand:
            continue
        eid, _, _, length = cand[0]
        used_edges.add(eid)
        lane_id = f"{eid}_0"
        cs_id = f"cs_{idx}"
        end_pos = min(length - 5.0, 50.0)
        start_pos = max(5.0, end_pos - 20.0)

        ET.SubElement(
            root,
            "chargingStation",
            {
                "id": cs_id,
                "lane": lane_id,
                "startPos": f"{start_pos:.1f}",
                "endPos": f"{end_pos:.1f}",
                "power": f"{power_w:.1f}",
                "efficiency": "0.90",
                "chargeInTransit": "0",
            },
        )
        stations.append(
            ChargingStationSpec(
                station_id=cs_id,
                edge_id=eid,
                lane_id=lane_id,
                node_id=n_id,
                power_w=power_w,
            )
        )

    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ")
    Path(out_add_xml).parent.mkdir(parents=True, exist_ok=True)
    tree.write(out_add_xml, encoding="utf-8", xml_declaration=True)
    return stations


def build_background_traffic_xml(
    net_xml_path: str,
    out_rou_xml: str,
    saturation: str = "moderate",
    sim_duration_s: int = 3600,
    seed: int = 42,
) -> Dict[str, object]:
    """
    Generate realistic background passenger traffic + EV delivery van vType.
    saturation:
      - 'low'       (~40% saturation)
      - 'moderate'  (~70% saturation)
      - 'congested' (~95% saturation)
    """
    rng = random.Random(seed)
    nodes, edges = parse_net_edges_and_nodes(net_xml_path)
    edge_ids = [e[0] for e in edges]

    # Vehicles per hour for 5x5 grid
    vph_map = {
        "low": 900,
        "moderate": 1800,
        "congested": 2900,
    }
    n_trips = int(vph_map.get(saturation, 1800) * (sim_duration_s / 3600.0))

    # Identify boundary/peripheral edges for realistic O-D flows
    xs = [coord[0] for coord in nodes.values()]
    ys = [coord[1] for coord in nodes.values()]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)

    def is_boundary(nid: str) -> bool:
        x, y = nodes[nid]
        return math.isclose(x, min_x) or math.isclose(x, max_x) or math.isclose(y, min_y) or math.isclose(y, max_y)

    boundary_edges = [e[0] for e in edges if is_boundary(e[1]) or is_boundary(e[2])]
    if len(boundary_edges) < 4:
        boundary_edges = edge_ids

    root = ET.Element("routes")

    # Background passenger car vType
    ET.SubElement(
        root,
        "vType",
        {
            "id": "passenger_car",
            "vClass": "passenger",
            "accel": "2.6",
            "decel": "4.5",
            "sigma": "0.5",
            "length": "4.5",
            "maxSpeed": "13.89",
            "color": "0.7,0.7,0.7",
        },
    )

    # Electric delivery van vType with SUMO BatteryDevice
    ev_type = ET.SubElement(
        root,
        "vType",
        {
            "id": "ev_delivery",
            "vClass": "delivery",
            "emissionClass": "Energy/unknown",
            "accel": "2.2",
            "decel": "4.0",
            "sigma": "0.3",
            "length": "6.0",
            "maxSpeed": "12.5",
            "mass": "2400",
            "color": "0.0,0.8,0.2",
        },
    )
    ev_params = {
        "has.battery.device": "true",
        "device.battery.capacity": "40000",          # 40 kWh battery (Wh)
        "device.battery.vehicleMass": "2400",
        "device.battery.frontSurfaceArea": "4.5",
        "device.battery.airDragCoefficient": "0.38",
        "device.battery.internalMomentOfInertia": "0.01",
        "device.battery.radialDragCoefficient": "0.5",
        "device.battery.rollDragCoefficient": "0.012",
        "device.battery.constantPowerIntake": "250",
        "device.battery.propulsionEfficiency": "0.88",
        "device.battery.recuperationEfficiency": "0.70",
        "device.battery.stoppingThreshold": "0.1",
    }
    for k, v in ev_params.items():
        ET.SubElement(ev_type, "param", {"key": k, "value": v})

    # Generate background passenger trips sorted by departure time
    depart_times = sorted(rng.uniform(0, sim_duration_s - 60) for _ in range(n_trips))
    for idx, t_dep in enumerate(depart_times):
        orig = rng.choice(boundary_edges)
        dest = rng.choice(boundary_edges)
        while dest == orig:
            dest = rng.choice(boundary_edges)
        ET.SubElement(
            root,
            "trip",
            {
                "id": f"bg_{idx}",
                "type": "passenger_car",
                "depart": f"{t_dep:.1f}",
                "from": orig,
                "to": dest,
            },
        )

    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ")
    Path(out_rou_xml).parent.mkdir(parents=True, exist_ok=True)
    tree.write(out_rou_xml, encoding="utf-8", xml_declaration=True)

    return {
        "saturation": saturation,
        "n_background_trips": n_trips,
        "sim_duration_s": sim_duration_s,
        "seed": seed,
    }


def generate_customer_orders(
    net_xml_path: str,
    depot_node: str,
    n_customers: int = 20,
    dynamic_fraction: float = 0.35,
    sim_duration_s: int = 1800,
    seed: int = 42,
    exclude_nodes: List[str] | None = None,
) -> List[CustomerOrder]:
    """Generate realistic urban freight customer orders with time windows & dynamic arrivals."""
    rng = random.Random(seed)
    nodes, edges = parse_net_edges_and_nodes(net_xml_path)
    excluded = set(exclude_nodes or []) | {depot_node}

    # Map node -> one incoming edge
    node_to_edge: Dict[str, str] = {}
    for eid, frm, to, length in edges:
        if to not in node_to_edge and length >= 60.0:
            node_to_edge[to] = eid

    candidate_nodes = [n for n in sorted(nodes.keys()) if n not in excluded and n in node_to_edge]
    orders: List[CustomerOrder] = []
    n_dynamic = int(round(n_customers * dynamic_fraction))
    n_static = n_customers - n_dynamic

    for i in range(n_customers):
        n_id = rng.choice(candidate_nodes)
        edge_id = node_to_edge[n_id]
        demand = rng.choice([20.0, 40.0, 60.0, 80.0, 100.0])
        if i < n_static:
            release = 0.0
            tw_start = rng.uniform(120.0, 600.0)
        else:
            release = rng.uniform(180.0, sim_duration_s * 0.45)
            tw_start = release + rng.uniform(120.0, 360.0)
        tw_end = tw_start + rng.uniform(420.0, 900.0)
        orders.append(
            CustomerOrder(
                order_id=f"C{i+1:02d}",
                node_id=n_id,
                edge_id=edge_id,
                demand_kg=demand,
                tw_start_s=round(tw_start, 1),
                tw_end_s=round(tw_end, 1),
                service_time_s=20.0,
                release_time_s=round(release, 1),
            )
        )
    return orders


def write_sumocfg(
    out_cfg_path: str,
    net_file: str,
    route_file: str,
    add_file: str,
    sim_duration_s: int = 3600,
    step_length_s: float = 1.0,
) -> None:
    """Create SUMO configuration file (.sumocfg)."""
    root = ET.Element("configuration")
    inp = ET.SubElement(root, "input")
    ET.SubElement(inp, "net-file", {"value": os.path.basename(net_file)})
    ET.SubElement(inp, "route-files", {"value": os.path.basename(route_file)})
    ET.SubElement(inp, "additional-files", {"value": os.path.basename(add_file)})

    t = ET.SubElement(root, "time")
    ET.SubElement(t, "begin", {"value": "0"})
    ET.SubElement(t, "end", {"value": str(sim_duration_s)})
    ET.SubElement(t, "step-length", {"value": str(step_length_s)})

    proc = ET.SubElement(root, "processing")
    ET.SubElement(proc, "time-to-teleport", {"value": "300"})
    ET.SubElement(proc, "ignore-route-errors", {"value": "true"})

    rep = ET.SubElement(root, "report")
    ET.SubElement(rep, "no-step-log", {"value": "true"})
    ET.SubElement(rep, "no-warnings", {"value": "true"})

    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ")
    Path(out_cfg_path).parent.mkdir(parents=True, exist_ok=True)
    tree.write(out_cfg_path, encoding="utf-8", xml_declaration=True)


def setup_grid5x5_scenarios(base_dir: str = "sumo_scenarios/grid5x5", seed: int = 42) -> None:
    """Prepare charging stations and Low/Moderate/Congested traffic scenarios for grid5x5."""
    net_path = os.path.join(base_dir, "grid5x5.net.xml")
    if not os.path.exists(net_path):
        raise FileNotFoundError(f"Missing {net_path}. Run netgenerate first.")

    # On a 5x5 grid, nodes are named A0..E4
    depot_node = "C2"
    station_nodes = ["B1", "D3"]

    add_path = os.path.join(base_dir, "charging_stations.add.xml")
    stations = build_charging_stations_xml(net_path, add_path, station_nodes)

    for sat in ("low", "moderate", "congested"):
        rou_path = os.path.join(base_dir, f"bg_{sat}.rou.xml")
        meta = build_background_traffic_xml(net_path, rou_path, saturation=sat, sim_duration_s=2400, seed=seed)
        cfg_path = os.path.join(base_dir, f"grid5x5_{sat}.sumocfg")
        write_sumocfg(cfg_path, net_path, rou_path, add_path, sim_duration_s=2400)
        print(f"[SUMO] Built {cfg_path} ({meta['n_background_trips']} background trips)")

    orders = generate_customer_orders(
        net_path,
        depot_node=depot_node,
        n_customers=20,
        dynamic_fraction=0.35,
        sim_duration_s=1800,
        seed=seed,
        exclude_nodes=station_nodes,
    )
    meta_out = {
        "depot_node": depot_node,
        "charging_stations": [asdict(s) for s in stations],
        "orders": [asdict(o) for o in orders],
    }
    with open(os.path.join(base_dir, "scenario_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta_out, f, indent=2)
    print(f"[SUMO] Saved {len(stations)} charging stations and {len(orders)} orders to scenario_meta.json")


if __name__ == "__main__":
    setup_grid5x5_scenarios()
