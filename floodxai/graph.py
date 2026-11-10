"""Flux graph: the physically adjacent network every model reads.

An edge exists only between stations that are ADJACENT ALONG THE CANAL (no other station in between, AHED canal
layer), across a control structure, or between a well and its nearest canal gauge / neighbouring wells.

    python -m floodxai.graph --split S_6 --part 1          # build (or load) and print the graph of a region

Node spaces
    state nodes   : WATER gauges then WELL gauges (these carry a predicted stage)
    tide nodes    : NOAA gauges (stage imposed, never predicted)
    ext nodes     : "outside" boundary of a one-sided structure (learnable constant stage)
Edge kinds
    canal   WATER-WATER, adjacent along AHED, flux = K psi(dh)
    gate    across a gated structure, flux = opening(t) K psi(dh)           (control series = GATE station)
    pump    across a pump station,   flux = pump(t) C dir                   (control series = PUMP station)
    ustruct across a structure whose control series is NOT in the data (an _H/_T pair with no GATE/PUMP
            station): flux = sigmoid(c_e) K psi(dh), c_e learnable constant
    seep    WELL-WATER nearest, flux = K psi(dh)
    gw      WELL-WELL Delaunay neighbours, flux = K psi(dh)
    tide    TIDE-WATER, flux = K psi(h_tide - h_canal + b)
Rain is NOT a node: every state node gets an inverse-distance mix of its k nearest rain gauges.
"""
from __future__ import annotations

import heapq
import json
import math
import pickle
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from .config import AHED_GEOJSON, CACHE_DIR
from .data import FloodData, Station

EDGE_KINDS = ["canal", "gate", "pump", "ustruct", "seep", "gw", "tide"]
KIND_ID = {k: i for i, k in enumerate(EDGE_KINDS)}
STRUCT_SUFFIXES = ("_S", "_C", "_P", "_O", "_W", "_G", "_B")


@dataclass
class Edge:
    a: int                 # index in the unified stage vector (state | tide | ext)
    b: int
    kind: str
    ctrl_idx: int = -1     # index into graph.ctrl_names for gate / pump
    length_km: float = 0.0
    pump_dir_known: int = 0    # +1: a is suction (H) and b is discharge (T); 0: unknown (learned)
    note: str = ""
    drop_cm: float = 0.0       # design 9.2: downstream invert below the upstream sill (cm); free discharge until h_b > drop
    drop_known: int = 0        # 1: drop_cm is a measured elevation (fixed); 0: unknown (learned as softplus, init ~0)


@dataclass
class FluxGraph:
    water_names: List[str]
    well_names: List[str]
    state_lon: List[float]
    state_lat: List[float]
    ctrl_names: List[str]
    ctrl_types: List[str]
    rain_names: List[str]
    rain_w: np.ndarray                     # [n_state, n_rain] rows sum to 1 (or 0 if no gauge in range)
    tide_ids: List[str]
    n_ext: int
    ext_names: List[str]
    ext_init_cm: List[float]
    edges: List[Edge]
    meta: Dict = field(default_factory=dict)

    # ---- sizes
    @property
    def n_water(self) -> int:
        return len(self.water_names)

    @property
    def n_well(self) -> int:
        return len(self.well_names)

    @property
    def n_state(self) -> int:
        return self.n_water + self.n_well

    @property
    def n_tide(self) -> int:
        return len(self.tide_ids)

    @property
    def n_stage(self) -> int:
        return self.n_state + self.n_tide + self.n_ext

    @property
    def state_names(self) -> List[str]:
        return self.water_names + self.well_names

    def state_index(self, name: str) -> int:
        return self.state_names.index(name)

    # ---- io
    def save(self, path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        obj = asdict(self)
        obj["rain_w"] = self.rain_w.tolist()
        json.dump(obj, open(path, "w"), indent=1)

    @staticmethod
    def load(path) -> "FluxGraph":
        obj = json.load(open(path))
        obj["edges"] = [Edge(**e) for e in obj["edges"]]
        obj["rain_w"] = np.asarray(obj["rain_w"], dtype=np.float32)
        return FluxGraph(**obj)

    def summary(self) -> str:
        from collections import Counter
        c = Counter(e.kind for e in self.edges)
        deg = Counter()
        for e in self.edges:
            deg[e.a] += 1
            deg[e.b] += 1
        iso = [n for i, n in enumerate(self.state_names) if deg[i] == 0]
        lines = [f"state nodes: {self.n_water} WATER + {self.n_well} WELL, tide {self.n_tide}, ext {self.n_ext}",
                 f"edges by kind: {dict(c)}  total {len(self.edges)}",
                 f"controls used: {len(self.ctrl_names)} ({Counter(self.ctrl_types)})",
                 f"rain gauges used: {len(self.rain_names)}; state nodes without rain: "
                 f"{int((self.rain_w.sum(1) == 0).sum())}",
                 f"isolated state nodes (no edge at all): {len(iso)} {iso[:10]}"]
        for k, v in self.meta.items():
            if isinstance(v, (list, dict)) and len(str(v)) > 300:
                lines.append(f"meta.{k}: ({len(v)} items)")
            else:
                lines.append(f"meta.{k}: {v}")
        return "\n".join(lines)


# ----------------------------------------------------------------------------- geometry helpers
def _proj_factory(lat0: float):
    kx = 111.32 * math.cos(math.radians(lat0))
    ky = 110.574

    def proj(lon: float, lat: float) -> Tuple[float, float]:
        return lon * kx, lat * ky

    return proj


def _stem(name: str) -> str:
    for suf in STRUCT_SUFFIXES:
        if name.endswith(suf):
            return name[: -len(suf)]
    return name


# ----------------------------------------------------------------------------- AHED network
def load_ahed_lines(path: str, bbox: Tuple[float, float, float, float], pad_deg: float = 0.03,
                    use_cache: bool = True) -> List[List[Tuple[float, float]]]:
    lon0, lat0, lon1, lat1 = bbox[0] - pad_deg, bbox[1] - pad_deg, bbox[2] + pad_deg, bbox[3] + pad_deg
    key = f"ahed_{lon0:.3f}_{lat0:.3f}_{lon1:.3f}_{lat1:.3f}.pkl"
    cache = CACHE_DIR / key
    if use_cache and cache.exists():
        return pickle.load(open(cache, "rb"))
    print(f"[graph] loading AHED {path} (this takes ~1 min) ...", flush=True)
    g = json.load(open(path))
    lines: List[List[Tuple[float, float]]] = []
    for f in g["features"]:
        geom = f.get("geometry") or {}
        gt = geom.get("type")
        if gt == "LineString":
            parts = [geom["coordinates"]]
        elif gt == "MultiLineString":
            parts = geom["coordinates"]
        else:
            continue
        for part in parts:
            if len(part) < 2:
                continue
            xs = [c[0] for c in part]
            ys = [c[1] for c in part]
            if max(xs) < lon0 or min(xs) > lon1 or max(ys) < lat0 or min(ys) > lat1:
                continue
            lines.append([(float(c[0]), float(c[1])) for c in part])
    del g
    if use_cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        pickle.dump(lines, open(cache, "wb"))
    print(f"[graph] AHED lines in bbox: {len(lines)}", flush=True)
    return lines


class CanalNetwork:
    """Undirected graph of AHED vertices (snapped to a 0.0002-degree grid so touching polylines join),
    with stations inserted as extra vertices on their nearest polyline."""

    def __init__(self, lines, lat0: float, join_tol_deg: float = 0.0002):
        self.proj = _proj_factory(lat0)
        self.tol = join_tol_deg
        self.adj: Dict[Tuple, Dict[Tuple, float]] = {}
        self.lines = lines
        for line in lines:
            for p, q in zip(line[:-1], line[1:]):
                self._add(self._key(p), self._key(q), self._dist(p, q))
        # spatial index for snapping
        from shapely.geometry import LineString
        from shapely.strtree import STRtree
        self.geoms = [LineString([self.proj(*c) for c in line]) for line in lines]
        self.tree = STRtree(self.geoms)

    def _key(self, p) -> Tuple[int, int]:
        return (int(round(p[0] / self.tol)), int(round(p[1] / self.tol)))

    def _dist(self, p, q) -> float:
        x0, y0 = self.proj(*p)
        x1, y1 = self.proj(*q)
        return math.hypot(x1 - x0, y1 - y0)

    def _add(self, u, v, w: float) -> None:
        if u == v:
            return
        self.adj.setdefault(u, {})
        self.adj.setdefault(v, {})
        if w < self.adj[u].get(v, float("inf")):
            self.adj[u][v] = w
            self.adj[v][u] = w

    def snap_station(self, name: str, lon: float, lat: float, max_km: float) -> Optional[float]:
        """Insert vertex ('ST', name) on the nearest polyline if within max_km. Returns snap distance."""
        from shapely.geometry import Point
        P = Point(*self.proj(lon, lat))
        idx = self.tree.nearest(P)
        if idx is None:
            return None
        idx = int(idx)
        geom = self.geoms[idx]
        d = float(geom.distance(P))
        if d > max_km:
            return None
        pos = float(geom.project(P))
        line = self.lines[idx]
        cum = 0.0
        node = ("ST", name)
        for p, q in zip(line[:-1], line[1:]):
            seg = self._dist(p, q)
            if cum + seg >= pos or (p, q) == (line[-2], line[-1]):
                self._add(node, self._key(p), max(pos - cum, 0.0))
                self._add(node, self._key(q), max(cum + seg - pos, 0.0))
                break
            cum += seg
        return d

    def adjacent_stations(self, station_nodes: Set[Tuple], cutoff_km: float) -> Dict[Tuple, Dict[Tuple, float]]:
        """For each station vertex, Dijkstra where OTHER station vertices are barriers: they are reached
        (recorded with their distance) but never expanded. Result: along-canal neighbours only."""
        out: Dict[Tuple, Dict[Tuple, float]] = {}
        for s in station_nodes:
            if s not in self.adj:
                out[s] = {}
                continue
            dist = {s: 0.0}
            found: Dict[Tuple, float] = {}
            counter = 0                       # heap tie-breaker: vertex keys are mixed tuples, not comparable
            pq = [(0.0, counter, s)]
            while pq:
                d, _, u = heapq.heappop(pq)
                if d > dist.get(u, float("inf")):
                    continue
                if u != s and u in station_nodes:
                    found[u] = d
                    continue
                if d > cutoff_km:
                    break
                for v, w in self.adj[u].items():
                    nd = d + w
                    if nd <= cutoff_km and nd < dist.get(v, float("inf")):
                        dist[v] = nd
                        counter += 1
                        heapq.heappush(pq, (nd, counter, v))
            out[s] = found
        return out


# ----------------------------------------------------------------------------- builder
def build_flux_graph(data: FloodData, snap_km: float = 0.25, canal_cutoff_km: float = 40.0,
                     canal_k: int = 3, canal_max_km: float = 20.0,
                     seep_km: float = 5.0, gw_km: float = 8.0, rain_k: int = 3, rain_km: float = 40.0,
                     tide_k: int = 3, tide_km: float = 30.0, ahed_path: str = AHED_GEOJSON,
                     verbose: bool = True) -> FluxGraph:
    st = data.stations
    water = st["WATER"]
    wells = st["WELL"]
    gates = st["GATE"]
    pumps = st["PUMP"]
    rains = st["RAIN"]
    lons = [s.lon for t in ("WATER", "WELL", "GATE", "PUMP") for s in st[t]]
    lats = [s.lat for t in ("WATER", "WELL", "GATE", "PUMP") for s in st[t]]
    bbox = (min(lons), min(lats), max(lons), max(lats))
    lat0 = float(np.mean(lats))
    proj = _proj_factory(lat0)
    meta: Dict = {"bbox": bbox, "snap_km": snap_km, "canal_cutoff_km": canal_cutoff_km, "seep_km": seep_km,
                  "gw_km": gw_km, "rain_k": rain_k, "rain_km": rain_km, "tide_k": tide_k, "tide_km": tide_km}

    lines = load_ahed_lines(ahed_path, bbox)
    net = CanalNetwork(lines, lat0)

    water_names = [s.name for s in water]
    water_set = set(water_names)
    ctrl_by_name: Dict[str, Station] = {s.name: s for s in gates + pumps}
    ctrl_type: Dict[str, str] = {s.name: "GATE" for s in gates}
    ctrl_type.update({s.name: "PUMP" for s in pumps})

    # ---- 1. snap WATER gauges and every control structure onto the canal network
    snapped: Dict[str, float] = {}
    unsnapped: List[str] = []
    for s in water + gates + pumps:
        d = net.snap_station(s.name, s.lon, s.lat, snap_km)
        if d is None:
            unsnapped.append(s.name)
        else:
            snapped[s.name] = d
    meta["unsnapped"] = unsnapped
    meta["snap_dist_km_p50"] = float(np.median(list(snapped.values()))) if snapped else None

    station_nodes = {("ST", n) for n in snapped}
    adj = net.adjacent_stations(station_nodes, canal_cutoff_km)

    def nbrs(name: str) -> Dict[str, float]:
        return {v[1]: d for v, d in adj.get(("ST", name), {}).items()}

    # ---- 2. structures: pair by stem, decide the two sides
    n_state = len(water) + len(wells)
    tide_off = n_state
    ext_names: List[str] = []
    ext_init: List[float] = []
    edges: List[Edge] = []
    ctrl_names: List[str] = []
    ctrl_types: List[str] = []
    wmean = data.stats["WATER"]["mean"]

    def widx(name: str) -> int:
        return water_names.index(name)

    def new_ext(label: str, init_cm: float) -> int:
        ext_names.append(label)
        ext_init.append(float(init_cm))
        return -1  # placeholder; resolved after tide count known

    def add_ctrl(name: str) -> int:
        ctrl_names.append(name)
        ctrl_types.append(ctrl_type[name])
        return len(ctrl_names) - 1

    blocked_pairs: Set[Tuple[str, str]] = set()   # WATER pairs that must NOT get a canal edge
    struct_log: List[Dict] = []
    ext_edges: List[Tuple[int, str, str, int, int, str]] = []   # (water_idx, ext_label, kind, ctrl_idx, dir, note)

    for cname, cs in ctrl_by_name.items():
        stem = _stem(cname)
        H, T = f"{stem}_H", f"{stem}_T"
        hasH, hasT = H in water_set, T in water_set
        kind = "gate" if ctrl_type[cname] == "GATE" else "pump"
        ci = add_ctrl(cname)
        if hasH and hasT:
            edges.append(Edge(a=widx(H), b=widx(T), kind=kind, ctrl_idx=ci, length_km=0.0,
                              pump_dir_known=1 if kind == "pump" else 0, note="H/T pair"))
            blocked_pairs.add((H, T))
            struct_log.append({"ctrl": cname, "sides": [H, T], "how": "H/T pair"})
            continue
        # one or zero known sides: use along-canal neighbours of the structure itself
        nb = {k: v for k, v in nbrs(cname).items() if k in water_set}
        known = H if hasH else (T if hasT else None)
        cand = sorted((v, k) for k, v in nb.items() if k != known)
        if known is None and len(cand) >= 2 and _stem(cand[0][1]) == _stem(cand[1][1]):
            # the two nearest gauges are the H/T pair of ANOTHER structure: this culvert sits beside it and
            # must not be wired across it -- attach to the nearer side only (other side = outside)
            cand = cand[:1]
        if known is not None and cand:
            other = cand[0][1]
            a, b = (known, other) if hasH else (other, known)
            edges.append(Edge(a=widx(a), b=widx(b), kind=kind, ctrl_idx=ci, length_km=cand[0][0],
                              pump_dir_known=1 if kind == "pump" else 0, note=f"{'H' if hasH else 'T'} + canal nbr"))
            blocked_pairs.add((a, b))
            struct_log.append({"ctrl": cname, "sides": [a, b], "how": "one side + canal neighbour"})
        elif known is None and len(cand) >= 2:
            a, b = cand[0][1], cand[1][1]
            edges.append(Edge(a=widx(a), b=widx(b), kind=kind, ctrl_idx=ci, length_km=cand[0][0] + cand[1][0],
                              pump_dir_known=0, note="two canal nbrs"))
            blocked_pairs.add((a, b))
            struct_log.append({"ctrl": cname, "sides": [a, b], "how": "two canal neighbours"})
        elif known is not None or len(cand) == 1:
            side = known if known is not None else cand[0][1]
            init = float(wmean[widx(side)])
            label = f"EXT:{cname}"
            new_ext(label, init)
            # suction side known (H) -> edge side->ext; discharge side known (T) -> edge ext->side;
            # neither known -> direction is learned (pdir = 0)
            pdir = 1 if (kind == "pump" and known is not None) else 0
            if hasT or known is None:
                ext_edges.append((widx(side), label, kind, ci, pdir, "ext->side"))
            else:
                ext_edges.append((widx(side), label, kind, ci, pdir, "side->ext"))
            struct_log.append({"ctrl": cname, "sides": [side, label], "how": "one side + EXT"})
        else:
            struct_log.append({"ctrl": cname, "sides": [], "how": "UNATTACHED (no canal neighbour)"})
            ctrl_names.pop()
            ctrl_types.pop()
    # structures we have both sides of but no control series for
    stems_with_ctrl = {_stem(c) for c in ctrl_by_name}
    for name in water_names:
        if name.endswith("_H"):
            stem = name[:-2]
            T = f"{stem}_T"
            if T in water_set and stem not in stems_with_ctrl:
                edges.append(Edge(a=widx(name), b=widx(T), kind="ustruct", note="H/T pair, no control data"))
                blocked_pairs.add((name, T))
                struct_log.append({"ctrl": None, "sides": [name, T], "how": "ustruct"})
    meta["structures"] = struct_log

    # ---- 3. canal edges between along-canal adjacent WATER gauges (structures are barriers).
    # In a gridded canal system "no other gauge on the path" alone is not sparse (a detour around a
    # gauge is almost always available), so each gauge keeps only its canal_k nearest along-canal
    # neighbours within canal_max_km; the union over both directions is the edge set.
    keep: Dict[str, List[Tuple[float, str]]] = {}
    for wn in water_names:
        cands = sorted((d, o) for o, d in nbrs(wn).items() if o in water_set and d <= canal_max_km)
        keep[wn] = cands[:canal_k]
    seen: Set[Tuple[str, str]] = set()
    for wn in water_names:
        for d, other in keep[wn]:
            key = tuple(sorted((wn, other)))
            if key in seen:
                continue
            seen.add(key)
            if (wn, other) in blocked_pairs or (other, wn) in blocked_pairs:
                continue
            edges.append(Edge(a=widx(key[0]), b=widx(key[1]), kind="canal", length_km=float(d)))
    meta["canal_k"], meta["canal_max_km"] = canal_k, canal_max_km

    # ---- 4. wells: seepage to nearest WATER gauge, Delaunay neighbours among wells
    wpts = np.array([proj(s.lon, s.lat) for s in water]) if water else np.zeros((0, 2))
    epts = np.array([proj(s.lon, s.lat) for s in wells]) if wells else np.zeros((0, 2))
    n_seep_missing = 0
    for j, s in enumerate(wells):
        if len(wpts):
            d = np.hypot(wpts[:, 0] - epts[j, 0], wpts[:, 1] - epts[j, 1])
            i = int(np.argmin(d))
            if d[i] <= seep_km:
                edges.append(Edge(a=len(water) + j, b=i, kind="seep", length_km=float(d[i])))
            else:
                n_seep_missing += 1
    meta["wells_without_seep_edge"] = n_seep_missing
    if len(wells) >= 3:
        from scipy.spatial import Delaunay
        try:
            tri = Delaunay(epts)
            pairs = set()
            for simplex in tri.simplices:
                for u in range(3):
                    for v in range(u + 1, 3):
                        pairs.add(tuple(sorted((int(simplex[u]), int(simplex[v])))))
            for u, v in sorted(pairs):
                d = float(np.hypot(*(epts[u] - epts[v])))
                if d <= gw_km:
                    edges.append(Edge(a=len(water) + u, b=len(water) + v, kind="gw", length_km=d))
        except Exception as ex:  # collinear etc.
            meta["delaunay_error"] = str(ex)

    # ---- 5. tide gauges -> nearest coastal WATER gauges (prefer the seaward _T side of structures)
    tide_ids = list(data.tide_ids)
    tide_log = []
    for g, gid in enumerate(tide_ids):
        gx, gy = proj(data.tide_lon[g], data.tide_lat[g])
        d = np.hypot(wpts[:, 0] - gx, wpts[:, 1] - gy) if len(wpts) else np.zeros(0)
        order = np.argsort(d)
        pref = [i for i in order if d[i] <= tide_km and water_names[i].endswith("_T")]
        rest = [i for i in order if d[i] <= tide_km and not water_names[i].endswith("_T")]
        chosen = (pref + rest)[:tide_k]
        for i in chosen:
            edges.append(Edge(a=tide_off + g, b=int(i), kind="tide", length_km=float(d[i])))
        tide_log.append({"gauge": gid, "connected": [water_names[i] for i in chosen],
                         "km": [round(float(d[i]), 1) for i in chosen]})
    meta["tide"] = tide_log

    # resolve ext indices (after tide count is known)
    ext_off = tide_off + len(tide_ids)
    for (wi, label, kind, ci, pdir, note) in ext_edges:
        ei = ext_off + ext_names.index(label)
        if note == "ext->side":
            edges.append(Edge(a=ei, b=wi, kind=kind, ctrl_idx=ci, pump_dir_known=(1 if pdir else 0), note=note))
        else:
            edges.append(Edge(a=wi, b=ei, kind=kind, ctrl_idx=ci, pump_dir_known=(1 if pdir else 0), note=note))

    # ---- 6. rain: inverse-distance mix of the k nearest gauges within rain_km, per state node
    spts = np.concatenate([wpts, epts], 0) if len(epts) else wpts
    rpts = np.array([proj(s.lon, s.lat) for s in rains]) if rains else np.zeros((0, 2))
    rain_w = np.zeros((n_state, len(rains)), np.float32)
    for i in range(n_state):
        if not len(rpts):
            break
        d = np.hypot(rpts[:, 0] - spts[i, 0], rpts[:, 1] - spts[i, 1])
        order = [j for j in np.argsort(d)[:rain_k] if d[j] <= rain_km]
        if not order:
            continue
        w = np.array([1.0 / max(d[j], 0.5) for j in order])
        w = w / w.sum()
        for j, wj in zip(order, w):
            rain_w[i, j] = wj
    used = np.where(rain_w.sum(0) > 0)[0]
    rain_names = [rains[j].name for j in used]
    rain_w = rain_w[:, used]

    fg = FluxGraph(water_names=water_names, well_names=[s.name for s in wells],
                   state_lon=[s.lon for s in water] + [s.lon for s in wells],
                   state_lat=[s.lat for s in water] + [s.lat for s in wells],
                   ctrl_names=ctrl_names, ctrl_types=ctrl_types, rain_names=rain_names, rain_w=rain_w,
                   tide_ids=tide_ids, n_ext=len(ext_names), ext_names=ext_names, ext_init_cm=ext_init,
                   edges=edges, meta=meta)
    # sanity: every edge endpoint inside the unified stage vector
    for e in fg.edges:
        assert 0 <= e.a < fg.n_stage and 0 <= e.b < fg.n_stage, e
        assert e.a != e.b, e
    if verbose:
        print("[graph] " + fg.summary().replace("\n", "\n[graph] "), flush=True)
    return fg


def build_or_load_graph(data: FloodData, path: Optional[str] = None, rebuild: bool = False, **kw) -> FluxGraph:
    path = Path(path) if path else CACHE_DIR / f"fluxgraph_{data.split}_part{data.part}.json"
    if path.exists() and not rebuild:
        g = FluxGraph.load(path)
        print(f"[graph] loaded {path}\n[graph] " + g.summary().replace("\n", "\n[graph] "), flush=True)
        return g
    g = build_flux_graph(data, **kw)
    g.save(path)
    print(f"[graph] saved {path}", flush=True)
    return g


if __name__ == "__main__":
    import argparse
    from .data import load_flood_data
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="S_6")
    ap.add_argument("--part", type=int, default=1)
    ap.add_argument("--rebuild", action="store_true")
    A = ap.parse_args()
    d = load_flood_data(A.split, A.part)
    g = build_or_load_graph(d, rebuild=A.rebuild)
    print(json.dumps(g.meta.get("structures", []), indent=1)[:4000])
