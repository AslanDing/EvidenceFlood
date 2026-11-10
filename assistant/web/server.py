"""The interactive assistant page: the four Miami-Dade scenario forecasters (seed 42) replayed on the saved 2019 test
year, with the model's graph on a map, the forecast card, the nodes linked to a station, the minimum crossing
rainfall, the driver and what-if views and the chat with the LLM agent.  Every number comes from engine.py / tools.py.

    python -B assistant/web/server.py --port 8810           (the LLM: assistant/serve_llm.sh, or ASSISTANT_LLM_URL)
    then open http://localhost:8810  (English: /en); on a remote host, tunnel the port with ssh -N -L 8810:127.0.0.1:8810

Binds 127.0.0.1 only. One lock per model. Writes only into assistant/web/logs.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import threading
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from aiohttp import ClientSession, ClientTimeout, web

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import agent as A                   # noqa: E402
import chat as CH                   # noqa: E402
from engine import C, AgentEngine   # noqa: E402
from llm import BASE_URL, LLM, MODEL  # noqa: E402
from tools import CLASS_TEXT, ToolBox, d2, r2  # noqa: E402

STATIC = HERE / "static"
LOGS = HERE / "logs"
PERIOD = "test"
DEFAULT_K, DEFAULT_MODEL = 951, C.DEFAULT_MODEL   # 2019-09-02 18:00, the issue time with the largest rain forecast
MODELS = list(C.MODELS)
# leave-one-out re-runs of the Shapley game (the same coalitions as engine.shapley): key -> coalition players
CF = {"without_rain": "ST", "without_surge": "RT", "tide_reference": "RS", "reference": ""}


def _rl(x, d=2):
    return [None if (v is None or not np.isfinite(v)) else round(float(v), d) for v in x]


class Site:
    def __init__(self):
        self.eng, self.tb, self.lock = {}, {}, {}
        self.glock = threading.Lock()
        self.llm = LLM(cache_dir=LOGS / "llm_cache", log=LOGS / "llm_calls.jsonl")

    def get(self, model: str):
        assert model in MODELS, f"unknown model {model}"
        with self.glock:
            if model not in self.eng:
                e = AgentEngine(model, 42, PERIOD, "cpu")
                self.eng[model], self.tb[model], self.lock[model] = e, ToolBox(e), threading.Lock()
        return self.eng[model], self.tb[model], self.lock[model]

    # ------------------------------------------------------------------ static facts, incl. the model graph
    def meta(self) -> dict:
        e, _, _ = self.get(DEFAULT_MODEL)
        d, g = e.data, e.graph
        Nw, Ns = g.n_water, g.n_state
        pos, nodes = {}, []
        for i, nm in enumerate(g.state_names):
            pos[i] = (float(g.state_lon[i]), float(g.state_lat[i]))
            nodes.append({"i": i, "name": nm, "kind": "canal" if i < Nw else "well", "lon": pos[i][0], "lat": pos[i][1]})
        tide_ids = [str(x) for x in d.tide_ids]
        for k, gid in enumerate(g.tide_ids):
            n = Ns + k
            ti = tide_ids.index(str(gid))
            pos[n] = (float(d.tide_lon[ti]), float(d.tide_lat[ti]))
            nodes.append({"i": n, "name": f"TIDE:{gid}", "kind": "tide", "lon": pos[n][0], "lat": pos[n][1]})
        coords = {s.name: (float(s.lon), float(s.lat)) for t in ("GATE", "PUMP") for s in d.stations.get(t, [])}
        ext0 = Ns + g.n_tide
        for x, label in enumerate(g.ext_names):                   # fixed-stage external nodes: drawn beside their link
            n = ext0 + x
            lon = lat = None
            for ed in g.edges:
                if n not in (ed.a, ed.b):
                    continue
                if ed.ctrl_idx >= 0 and g.ctrl_names[ed.ctrl_idx] in coords:
                    lon, lat = coords[g.ctrl_names[ed.ctrl_idx]]
                    lon, lat = lon + 0.004, lat + 0.004
                    break
                other = ed.b if ed.a == n else ed.a
                if other in pos:
                    lon, lat = pos[other][0] + 0.004, pos[other][1] + 0.004
                    break
            if lon is not None:
                pos[n] = (lon, lat)
            nodes.append({"i": n, "name": f"EXT:{label}", "kind": "ext", "lon": lon, "lat": lat})
        edges = []
        for idx, ed in enumerate(g.edges):
            a, b = pos.get(ed.a), pos.get(ed.b)
            edges.append({"idx": idx, "kind": ed.kind, "a": ed.a, "b": ed.b,
                          "ctrl": g.ctrl_names[ed.ctrl_idx] if ed.ctrl_idx >= 0 else None,
                          "coords": [list(a), list(b)] if (a and b) else None})
        stations = [{"name": n, "lon": float(g.state_lon[i]), "lat": float(g.state_lat[i]),
                     "threshold_cm": round(float(e.thr[i]), 2), "has_ctrl": bool(e.has_ctrl[i])}
                    for i, n in enumerate(e.water_names)]
        ctrls = [{"name": c["name"], "type": c["type"], "lon": coords.get(c["name"], (None, None))[0],
                  "lat": coords.get(c["name"], (None, None))[1], "p1": round(c["p1"], 3), "p99": round(c["p99"], 3)}
                 for c in e.ctrl_info]
        rain = [{"name": s.name, "lon": float(s.lon), "lat": float(s.lat), "in_graph": s.name in g.rain_names}
                for s in d.stations.get("RAIN", [])]
        times = [e.times(k)["issue_time"] for k in range(len(e.starts))]
        win = json.loads((HERE.parent / "windows.json").read_text())["test"]
        notable = [{"k": k, "kind": kind, "time": times[k]} for kind in ("rain", "surge") for k in win[kind]]
        return {"models": [{"id": m, "name": C.MODELS[m]} for m in MODELS], "seed": 42, "period": "2019 test year",
                "issue_times": times, "default_k": DEFAULT_K, "default_model": DEFAULT_MODEL, "notable": notable,
                "stations": stations, "controls": ctrls, "nodes": nodes, "edges": edges, "rain_gauges": rain,
                "classes": CLASS_TEXT, "a_max_mm": round(float(e.A_max), 1),
                "sea_range_cm": [round(v, 1) for v in e.s_range], "horizon_h": int(e.L), "llm": MODEL}

    # ------------------------------------------------------------------ one issue time
    def window(self, model: str, k: int) -> dict:
        e, tb, lk = self.get(model)
        with lk:
            tb.set_window(k)
            peak = tb.wa["q0_pred"][:e.Nw].max(1)
            st = tb.target_station()
            sd = e.scenario_description(k)
        return {"k": k, "times": e.times(k), "target": st,
                "stations": [{"name": n, "peak_cm": round(float(peak[i]), 2), "margin_cm": d2(peak[i], e.thr[i])}
                             for i, n in enumerate(e.water_names)],
                "scenario": {"rain_fc_48h_mm": round(sd["rain"]["area_mean_total_48h_mm"], 1),
                             "surge_held_cm": {gid: round(v, 1) for gid, v in sd["surge_held_cm"].items()}}}

    def station(self, model: str, k: int, station: str, hours: int) -> dict:
        e, tb, lk = self.get(model)
        hours = int(np.clip(hours, 24, 168))
        with lk:
            tb.set_window(k)
            i = e.station_index[station]
            h = e.history(k, hours)
            fc, dr, rt = tb.forecast(station), tb.drivers(station), tb.rain_to_threshold(station)
            info = tb.station_info(station)
            curve = tb.wa["A_curve"][:, i]
            ob = e.observed(k)
        hist = [round(float(v), 2) if m else None for v, m in zip(h["h_past"][i], h["mask_past"][i])]
        obs = [round(float(v), 2) if m else None for v, m in zip(ob["h_future"][i], ob["mask_future"][i])]
        return {"station": station, "history_cm": hist, "q0_cm": _rl(tb.wa["q0_pred"][i]),
                "observed_after_cm": obs, "forecast": A.for_llm(fc), "drivers": A.for_llm(dr),
                "rain_to_threshold": A.for_llm(rt),
                "a_curve": {"mm": _rl(e.A_grid), "margin_cm": _rl(curve)}, "info": A.for_llm(info)}

    def drivers_cf(self, model: str, k: int, station: str) -> dict:
        """Forecast series with one driver removed (the leave-one-out coalitions of the Shapley game) and with all
        three removed (the reference). The peak of every series must equal the stored coalition value."""
        e, tb, lk = self.get(model)
        with lk, torch.no_grad():
            tb.set_window(k)
            i = e.station_index[station]
            b = e.batch(k)
            a = b["astro_future"]
            mu = a.mean(2, keepdim=True)
            cur = (a.max(2, keepdim=True).values - a.min(2, keepdim=True).values).clamp(min=1e-3)
            a_ref = mu + (a - mu) * (e.med_range.view(1, -1, 1) / cur)
            base = tb.wa["q0_pred"][i]
            thr = float(e.thr[i])
            out = {}
            for key, c in CF.items():
                bb = dict(b)
                bb["astro_future"] = a if "T" in c else a_ref
                o = e._apply_scenario(bb, ctrl="hold", surge="hold" if "S" in c else "zero",
                                      rain="fc" if "R" in c else "zero")
                p = e.model(o)["pred"][0, i].float().cpu().numpy()
                ck = "".join(sorted(c)) or "{}"
                stored = float(tb.wa["coalitions"][ck][i])
                assert abs(float(p.max()) - stored) < 1e-3, (key, float(p.max()), stored)
                out[key] = {"series_cm": _rl(p), "peak_cm": r2(p.max()), "peak_change_cm": d2(p.max(), base.max()),
                            "margin_cm": d2(p.max(), thr)}
        return {"station": station, "k": k, "runs": out}

    # ------------------------------------------------------------------ the driver nodes of a station
    def _unified_names(self, e) -> list:
        g = e.graph
        return list(g.state_names) + [f"TIDE:{t}" for t in g.tide_ids] + [f"EXT:{x}" for x in g.ext_names]

    def related(self, model: str, k: int, station: str) -> dict:
        """The nodes that drive a canal station in the model: the rain gauges mixed into its rain input
        (graph.rain_w, rows sum to 1), the tide gauges and the gates/pumps by graph distance (links), and its direct
        graph neighbours with the kind of each link."""
        e, tb, lk = self.get(model)
        g = e.graph
        i = e.station_index[station]
        names = self._unified_names(e)
        Ns = g.n_state
        dist = {i: 0}                                              # BFS over every link (undirected)
        q = [i]
        while q:
            u = q.pop(0)
            for v, _ in e.adj.get(u, []):
                if v not in dist:
                    dist[v] = dist[u] + 1
                    q.append(v)
        row = np.asarray(g.rain_w[i], dtype=float)
        rain = [{"node": g.rain_names[c], "weight": round(float(row[c]), 3)} for c in np.argsort(-row) if row[c] > 0]
        tide = sorted([{"node": f"TIDE:{gid}", "links": int(dist[Ns + t])} for t, gid in enumerate(g.tide_ids)
                       if (Ns + t) in dist], key=lambda x: x["links"])
        with lk:
            tb.set_window(k)
            ctrls = [{"node": c["name"], "type": c["type"], "links": int(c["hops"]),
                      "held_command": r2(e.held_ctrl(k, c["idx"])), "p1": r2(c["p1"]), "p99": r2(c["p99"])}
                     for c in e.nearest_controls(station)[:6]]
        nb = []
        for ed in g.edges:
            if i not in (ed.a, ed.b):
                continue
            o = ed.b if ed.a == i else ed.a
            nb.append({"node": names[o], "kind": "canal" if o < g.n_water else "well" if o < Ns else
                       "tide" if o < Ns + g.n_tide else "ext", "link": ed.kind,
                       "via": g.ctrl_names[ed.ctrl_idx] if ed.ctrl_idx >= 0 else None})
        return {"station": station, "k": k, "rain": rain, "tide": tide, "controls": ctrls, "neighbours": nb}

    def node_history(self, model: str, k: int, node: str, hours: int) -> dict:
        """The `hours` hours of one node strictly before the issue time's first forecast hour, in the model's input
        units; `measured` = data.masks (hours the benchmark filled are flagged). Tide gauges: astronomical tide and
        surge, no mask."""
        e, _, _ = self.get(model)
        d, g = e.data, e.graph
        hours = int(np.clip(hours, 24, 168))
        now = int(e.starts[k]) + int(e.Lin)
        a = now - hours
        series = []
        if node.startswith("TIDE:"):
            gid = node[5:]
            ti = [str(x) for x in d.tide_ids].index(gid)
            series.append({"part": "astro", "unit": "cm", "values": _rl(d.tide_astro[ti, a:now]), "measured": None})
            series.append({"part": "surge", "unit": "cm", "values": _rl(d.tide_surge[ti, a:now]), "measured": None})
            kind = "tide"
        else:
            if node in g.water_names:
                typ, kind = "WATER", "canal"
            elif node in g.well_names:
                typ, kind = "WELL", "well"
            elif node in g.rain_names or any(s.name == node for s in d.stations.get("RAIN", [])):
                typ, kind = "RAIN", "rain"
            elif node in g.ctrl_names:
                typ = g.ctrl_types[g.ctrl_names.index(node)]
                kind = typ.lower()
            else:
                raise KeyError(f"unknown node {node!r}")
            r = d.index_of(typ, node)
            x = np.asarray(d.series[typ][r, a:now], dtype=float)
            m = np.asarray(d.masks[typ][r, a:now]) > 0 if typ in d.masks else np.isfinite(x)
            if kind == "canal":                                    # the same values the forecast card draws
                h = e.history(k, hours)
                j = e.station_index[node]
                hm = h["mask_past"][j].astype(bool)
                assert np.allclose(x[hm], h["h_past"][j][hm], atol=1e-3), "node history differs from the model input"
            unit = {"canal": "cm", "well": "cm", "rain": "SFBench rain units", "gate": "command (fraction)",
                    "pump": "command (fraction)"}[kind]
            series.append({"part": "value", "unit": unit, "values": _rl(x, 3), "measured": [bool(v) for v in m]})
        return {"node": node, "kind": kind, "hours": hours, "x0": -(hours - 1), "series": series}

    def whatif(self, model: str, k: int, station: str, rain_mm: float, sea_cm: float, asset: str, setting: str) -> dict:
        e, tb, lk = self.get(model)
        ctrl = None
        if asset:
            c = e.ctrl_by_name[asset]
            assert setting in ("p1", "p99"), "setting must be p1 or p99"
            ctrl = (c["idx"], c[setting])
        rain = float(np.clip(rain_mm, 0, e.A_max)) if rain_mm else None
        with lk:
            tb.set_window(k)
            i = e.station_index[station]
            p = e.pred_edit(k, add_mm=rain, add_surge_cm=(sea_cm or None), ctrl_set=ctrl)[i]
            base = tb.wa["q0_pred"][i]
            held = e.held_ctrl(k, ctrl[0]) if ctrl else None
        labels = {}
        if rain:
            labels["more_rain"] = tb.evidence("added_rain")
        if sea_cm:
            labels["higher_sea"] = tb.evidence("higher_sea")
        if ctrl:
            labels["operate"] = tb.evidence("operate")
        thr = float(e.thr[i])
        return {"series_cm": _rl(p), "peak_cm": r2(p.max()), "peak_change_cm": d2(p.max(), base.max()),
                "model_warning": bool(p.max() - thr >= 0),
                "edits": {"rain_mm": rain, "sea_cm": sea_cm or None, "asset": asset or None, "setting": setting or None,
                          "held_command": None if held is None else r2(held),
                          "new_command": None if ctrl is None else r2(ctrl[1])},
                "evidence": labels, "note": "simulated outcome of the model, shown as information; not an instruction"}

    def chat(self, model: str, k: int, station: str, message: str, history: list) -> dict:
        e, tb, lk = self.get(model)
        with lk:
            tb.set_window(k)
            return CH.answer(self.llm, tb, station, message, history)


SITE: Site = None


def _json(obj, status=200):
    return web.json_response(obj, status=status, dumps=lambda x: json.dumps(x, ensure_ascii=False, default=float))


async def _blocking(fn, *a):
    return await asyncio.get_running_loop().run_in_executor(None, lambda: fn(*a))


def _wrap(handler):
    async def h(request):
        t0 = time.time()
        try:
            out = await handler(request)
            if isinstance(out, dict):
                out["server_seconds"] = round(time.time() - t0, 3)
                return _json(out)
            return out
        except (AssertionError, KeyError, ValueError) as ex:
            return _json({"error": f"{type(ex).__name__}: {ex}"}, 400)
        except Exception as ex:  # logged, reported
            (LOGS / "errors.log").open("a").write(time.strftime("%F %T ") + traceback.format_exc() + "\n")
            return _json({"error": f"{type(ex).__name__}: {ex}"}, 500)
    return h


def _q(request):
    q = request.query
    return q.get("model", DEFAULT_MODEL), int(q.get("k", DEFAULT_K))


async def h_meta(request):
    return await _blocking(SITE.meta)


async def h_window(request):
    m, k = _q(request)
    return await _blocking(SITE.window, m, k)


async def h_station(request):
    m, k = _q(request)
    return await _blocking(SITE.station, m, k, request.query["station"], int(request.query.get("hours", 72)))


async def h_drivers_cf(request):
    m, k = _q(request)
    return await _blocking(SITE.drivers_cf, m, k, request.query["station"])


async def h_related(request):
    m, k = _q(request)
    return await _blocking(SITE.related, m, k, request.query["station"])


async def h_node_history(request):
    m, k = _q(request)
    return await _blocking(SITE.node_history, m, k, request.query["node"], int(request.query.get("hours", 72)))


async def h_whatif(request):
    m, k = _q(request)
    q = request.query
    return await _blocking(SITE.whatif, m, k, q["station"], float(q.get("rain_mm", 0) or 0),
                           float(q.get("sea_cm", 0) or 0), q.get("asset", ""), q.get("setting", ""))


async def h_chat(request):
    b = await request.json()
    out = await _blocking(SITE.chat, b.get("model", DEFAULT_MODEL), int(b["k"]), b["station"], str(b["message"])[:2000],
                          list(b.get("history", []))[-8:])
    with (LOGS / "chat.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({"time": time.strftime("%F %T"), "request": b, "answer": out.get("shown")},
                           ensure_ascii=False) + "\n")
    return out


async def h_llm(request):
    try:
        async with ClientSession(timeout=ClientTimeout(total=3)) as s:
            async with s.get(BASE_URL.replace("/v1", "") + "/api/version") as r:
                return {"up": r.status == 200, "model": MODEL, "version": (await r.json()).get("version")}
    except Exception:
        return {"up": False, "model": MODEL}


async def h_index(request):
    return web.FileResponse(STATIC / "index.html")


def main():
    global SITE
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8810)
    ap.add_argument("--preload", default=C.DEFAULT_MODEL, help="comma list of model ids to load at start")
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    LOGS.mkdir(parents=True, exist_ok=True)
    SITE = Site()
    for m in [x for x in a.preload.split(",") if x]:
        SITE.get(m)

    @web.middleware
    async def no_cache(request, handler):
        resp = await handler(request)
        if request.path in ("/", "/en") or request.path.startswith("/static/"):
            resp.headers["Cache-Control"] = "no-cache"
        return resp

    app = web.Application(client_max_size=2 ** 20, middlewares=[no_cache])
    app.router.add_get("/", h_index)
    app.router.add_get("/en", h_index)
    for path, h in (("/api/meta", h_meta), ("/api/window", h_window), ("/api/station", h_station),
                    ("/api/drivers_cf", h_drivers_cf), ("/api/related", h_related),
                    ("/api/node_history", h_node_history), ("/api/whatif", h_whatif), ("/api/llm_status", h_llm)):
        app.router.add_get(path, _wrap(h))
    app.router.add_post("/api/chat", _wrap(h_chat))
    app.router.add_static("/static", STATIC)
    web.run_app(app, host="127.0.0.1", port=a.port, print=lambda *x: print(*x, flush=True))


if __name__ == "__main__":
    main()
