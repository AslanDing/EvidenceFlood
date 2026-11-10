#!/usr/bin/env python3
"""FluxGraph for pystorms beta, read from the .inp (not assumed), in floodxai's graph format.

The SWMM network becomes the flux graph that the unchanged floodxai forecasters read.

    state nodes  every junction then every storage unit, in .inp order (209); value = node DEPTH in cm
    tide node    OUT0 (the outfall stage is a driver; it is never predicted)
    edges        [CONDUITS]  -> "canal" (a = from node, b = to node); the conduit into OUT0 -> "tide" (a = OUT0)
                 [ORIFICES]  R2 -> "gate" reading control series R2;  R0, R1 (fixed, no control) -> "ustruct"
                 [WEIRS]     W0 -> "gate" reading control series W0
                 [PUMPS]     P0 -> "pump" reading control series P0, pump_dir_known = 1 (a = J56 suction, b = J55)
    drop_cm      gate / ustruct: (upstream invert + offset or crest height) - downstream invert, >= 0, in cm
                 (models.py: free discharge until the downstream DEPTH tops it; drop_known = 1)
    rain         one gauge RG1; rain_w = 1 on every node that is the outlet of at least one subcatchment
                 ([SUBCATCHMENTS] outlet column, subcatchment-to-subcatchment chains followed), 0 elsewhere
    controls     ctrl_names = R2, P0, W0 (pystorms action_space order), types GATE, PUMP, GATE

    python simulator/beta_graph.py [--inp simulator/inp/beta_stock_copy.inp] [--out graph_beta.json]
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from sim_paths import STOCK_COPY, WORK  # noqa: E402  (also puts this folder and the repository on sys.path)
import beta_inp as B  # noqa: E402
from floodxai.graph import Edge, FluxGraph  # noqa: E402

FT_TO_CM, FT_TO_KM = 30.48, 0.0003048
CTRL = ("R2", "P0", "W0")
CTRL_TYPES = ("GATE", "PUMP", "GATE")
DEFAULT_INP = STOCK_COPY


def build_beta_graph(inp=DEFAULT_INP) -> FluxGraph:
    inp = Path(inp)
    sec = B.sections(inp.read_text())
    junc = [r[0] for r in sec["[JUNCTIONS]"]]
    stor = [r[0] for r in sec["[STORAGE]"]]
    outf = [r[0] for r in sec["[OUTFALLS]"]]
    assert outf == [B.OUTFALL], outf
    state = junc + stor
    idx = {n: i for i, n in enumerate(state)}
    n_state = len(state)
    tide_idx = n_state                                          # OUT0 = the only tide node
    inv = {r[0]: float(r[1]) for s in ("[JUNCTIONS]", "[STORAGE]", "[OUTFALLS]") for r in sec[s]}
    edges, log = [], []

    for r in sec["[CONDUITS]"]:                                 # Name From To Length Roughness InOffset OutOffset ...
        name, a, b, length = r[0], r[1], r[2], float(r[3])
        if B.OUTFALL in (a, b):
            other = b if a == B.OUTFALL else a
            edges.append(Edge(a=tide_idx, b=idx[other], kind="tide", length_km=length * FT_TO_KM,
                              note=f"conduit {name} {a}->{b}; outfall flap gate = {sec['[OUTFALLS]'][0][4]} (not modelled by the tide edge)"))
            log.append({"link": name, "kind": "tide", "from": a, "to": b})
            continue
        edges.append(Edge(a=idx[a], b=idx[b], kind="canal", length_km=length * FT_TO_KM, note=f"conduit {name}"))

    def drop(a, b, off):
        return float(max(FT_TO_CM * (inv[a] + off - inv[b]), 0.0))

    for r in sec["[ORIFICES]"]:                                 # Name From To Type Offset Qcoeff Gated CloseTime
        name, a, b, off = r[0], r[1], r[2], float(r[4])
        if name in CTRL:
            edges.append(Edge(a=idx[a], b=idx[b], kind="gate", ctrl_idx=CTRL.index(name), note=f"orifice {name} (controllable)",
                              drop_cm=drop(a, b, off), drop_known=1))
            log.append({"link": name, "kind": "gate", "from": a, "to": b, "offset_ft": off})
        else:
            edges.append(Edge(a=idx[a], b=idx[b], kind="ustruct", note=f"orifice {name} (fixed, no control series)",
                              drop_cm=drop(a, b, off), drop_known=1))
            log.append({"link": name, "kind": "ustruct", "from": a, "to": b, "offset_ft": off})
    for r in sec["[WEIRS]"]:                                    # Name From To Type CrestHt Qcoeff ...
        name, a, b, crest = r[0], r[1], r[2], float(r[4])
        assert name in CTRL, f"weir {name} is not a pystorms control"
        edges.append(Edge(a=idx[a], b=idx[b], kind="gate", ctrl_idx=CTRL.index(name), note=f"weir {name} (controllable)",
                          drop_cm=drop(a, b, crest), drop_known=1))
        log.append({"link": name, "kind": "gate", "from": a, "to": b, "crest_ft": crest})
    for r in sec["[PUMPS]"]:                                    # Name From To Curve Status Startup Shutoff
        name, a, b = r[0], r[1], r[2]
        assert name in CTRL, f"pump {name} is not a pystorms control"
        edges.append(Edge(a=idx[a], b=idx[b], kind="pump", ctrl_idx=CTRL.index(name), pump_dir_known=1,
                          note=f"pump {name}: {a} suction -> {b} discharge; .inp start/stop depths {r[5]}/{r[6]} ft"))
        log.append({"link": name, "kind": "pump", "from": a, "to": b, "startup_ft": float(r[5]), "shutoff_ft": float(r[6])})

    # rain: nodes that receive subcatchment runoff (follow subcatchment -> subcatchment outlets to a node)
    sub = {r[0]: (r[1], r[2], float(r[3])) for r in sec["[SUBCATCHMENTS]"]}
    assert {g for g, _, _ in sub.values()} == {B.RAIN_GAUGE}
    recv_area = Counter()
    for s, (_, o, area) in sub.items():
        seen = {s}
        while o in sub:
            assert o not in seen, f"subcatchment outlet cycle at {o}"
            seen.add(o)
            o = sub[o][1]
        assert o in idx, f"subcatchment {s} drains to {o}, not a state node"
        recv_area[o] += area
    rain_w = np.zeros((n_state, 1), np.float32)
    for n in recv_area:
        rain_w[idx[n], 0] = 1.0

    g = FluxGraph(water_names=state, well_names=[], state_lon=[0.0] * n_state, state_lat=[0.0] * n_state,
                  ctrl_names=list(CTRL), ctrl_types=list(CTRL_TYPES), rain_names=[B.RAIN_GAUGE], rain_w=rain_w,
                  tide_ids=[B.OUTFALL], n_ext=0, ext_names=[], ext_init_cm=[], edges=edges,
                  meta={"system": "pystorms beta (SWMM 5.2.4)", "inp": str(inp), "inp_sha256": B.sha256(inp),
                        "state_value": "node depth (cm); head = depth + invert_cm", "structures": log,
                        "invert_cm": [inv[n] * FT_TO_CM for n in state], "outfall_invert_cm": inv[B.OUTFALL] * FT_TO_CM,
                        "rain_receiving_nodes": len(recv_area),
                        "rain_receiving_area_acres": {n: round(v, 3) for n, v in sorted(recv_area.items())}})
    for e in g.edges:
        assert 0 <= e.a < g.n_stage and 0 <= e.b < g.n_stage and e.a != e.b, e
    return g


def check_counts(g: FluxGraph, inp=DEFAULT_INP) -> dict:
    """Every .inp object accounted for exactly once."""
    sec = B.sections(Path(inp).read_text())
    c = Counter(e.kind for e in g.edges)
    n_link = sum(len(sec.get(s, [])) for s in ("[CONDUITS]", "[ORIFICES]", "[WEIRS]", "[PUMPS]", "[OUTLETS]"))
    out = {"inp_junctions": len(sec["[JUNCTIONS]"]), "inp_storage": len(sec["[STORAGE]"]), "inp_outfalls": len(sec["[OUTFALLS]"]),
           "inp_conduits": len(sec["[CONDUITS]"]), "inp_orifices": len(sec["[ORIFICES]"]), "inp_weirs": len(sec["[WEIRS]"]),
           "inp_pumps": len(sec["[PUMPS]"]), "inp_outlets": len(sec.get("[OUTLETS]", [])), "inp_links_total": n_link,
           "inp_subcatchments": len(sec["[SUBCATCHMENTS]"]),
           "graph_state_nodes": g.n_state, "graph_tide_nodes": g.n_tide, "graph_edges": len(g.edges), "graph_edges_by_kind": dict(c),
           "graph_rain_nodes": int((g.rain_w.sum(1) > 0).sum())}
    assert out["graph_state_nodes"] == out["inp_junctions"] + out["inp_storage"]
    assert out["graph_edges"] == n_link, (out["graph_edges"], n_link)
    assert c["canal"] + c["tide"] == out["inp_conduits"] and c["gate"] + c["ustruct"] == out["inp_orifices"] + out["inp_weirs"]
    assert c["pump"] == out["inp_pumps"] and c["tide"] == 1
    # connectivity: every state node reachable from OUT0 along edges
    adj = {}
    for e in g.edges:
        adj.setdefault(e.a, set()).add(e.b)
        adj.setdefault(e.b, set()).add(e.a)
    seen, todo = {g.n_state}, [g.n_state]
    while todo:
        u = todo.pop()
        for v in adj.get(u, ()):
            if v not in seen:
                seen.add(v)
                todo.append(v)
    out["state_nodes_connected_to_OUT0"] = len(seen) - 1
    deg = Counter()
    for e in g.edges:
        deg[e.a] += 1
        deg[e.b] += 1
    out["degree_state_nodes"] = {"min": min(deg[i] for i in range(g.n_state)), "max": max(deg[i] for i in range(g.n_state)),
                                 "mean": float(np.mean([deg[i] for i in range(g.n_state)]))}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", default=str(DEFAULT_INP))
    ap.add_argument("--out", default=str(WORK / "graph_beta.json"))
    a = ap.parse_args()
    g = build_beta_graph(a.inp)
    print(g.summary())
    chk = check_counts(g, a.inp)
    print(json.dumps(chk, indent=1))
    print(json.dumps(g.meta["structures"], indent=1))
    for e in g.edges:
        if e.kind != "canal":
            print(f"  {e.kind:8s} {g.state_names[e.a] if e.a < g.n_state else g.tide_ids[e.a - g.n_state]:>5s} -> "
                  f"{g.state_names[e.b]:>5s} ctrl={e.ctrl_idx} pdir={e.pump_dir_known} drop_cm={e.drop_cm:.1f}  {e.note}")
    g.save(a.out)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
