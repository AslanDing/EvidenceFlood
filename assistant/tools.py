"""The agent's tools: one AgentEngine (architecture x seed x period) and one issue time.

Every tool returns a JSON-safe dict with units, the query that produced it and its evidence label (labels.json).
Values are rounded for the LLM (cm to 2 decimals, mm to 1); the unrounded values stay in `_raw` for the checker.
All answers use issue-time information only (history up to the last input hour, q0 for the future drivers).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from engine import C, AgentEngine

HERE = Path(__file__).resolve().parent
LABELS = json.loads((HERE / "labels.json").read_text(encoding="utf-8"))
CLASS_TEXT = LABELS["classes"]
THRESHOLD_DEF = ("training-period (2015-2017) 95th percentile of the station's stage; a statistical proxy for high "
                 "water, not a flood level and not an official warning level")
SCENARIO_Q0 = ("issue-time scenario: rain = statistical 48-h rain forecast, storm surge held at its last value, gates "
               "and pumps held at their last commands, astronomical tide computed")
SETTINGS = {"p99": "the upper end of its training range (99th percentile of the command)",
            "p1": "the lower end of its training range (1st percentile of the command)"}


def r2(x) -> float:
    return float(np.round(float(x), 2))


def d2(a, b) -> float:
    """a - b between the printed (2-decimal) values, so a reader's own subtraction gives the printed difference (2018
    dev run: peak 126.03, threshold 127.04 and a margin printed as -1.0 made agents write an ungrounded 1.01)."""
    return r2(r2(a) - r2(b))


def r1(x) -> float:
    return float(np.round(float(x), 1))


class ToolBox:
    def __init__(self, eng: AgentEngine):
        self.eng = eng
        self.k: Optional[int] = None
        self.wa: Optional[Dict] = None
        self.log: List[Dict] = []

    # ------------------------------------------------------------------ window
    def set_window(self, k: int) -> Dict:
        if k != self.k:
            self.k = int(k)
            self.wa = self.eng.window_answers(self.k)          # q0 forecast, Shapley, A* for every station
            self.log = []
        return self.eng.times(self.k)

    def _i(self, station: str) -> int:
        if station not in self.eng.station_index:
            raise KeyError(f"unknown canal station {station!r}; names look like {self.eng.water_names[:3]}")
        return self.eng.station_index[station]

    def evidence(self, answer: str) -> Dict:
        e = LABELS["miami"][self.eng.arch][answer]
        out = {"on_miami_dade": CLASS_TEXT[e["class"]], "class": e["class"]}
        if e.get("text"):
            out["detail"] = e["text"]
        if e.get("arch_class"):
            out["same_architecture_on_simulated_networks"] = {"verdict": CLASS_TEXT[e["arch_class"]],
                                                             "class": e["arch_class"], "detail": e["arch_text"]}
        if e.get("must_travel"):
            out["caveats"] = list(e["must_travel"])
        return out

    def _done(self, tool: str, args: Dict, out: Dict) -> Dict:
        out = {"tool": tool, "args": args, "model": self.eng.arch_name, "seed": self.eng.seed,
               "issue_time": self.eng.times(self.k)["issue_time"], **out}
        self.log.append(out)
        return out

    def _peak(self, i: int, series: np.ndarray):
        s = series[i]
        j = int(np.argmax(s))
        return float(s[j]), j + 1

    # ------------------------------------------------------------------ tools
    def forecast(self, station: str) -> Dict:
        i = self._i(station)
        peak, lead = self._peak(i, self.wa["q0_pred"])
        thr = float(self.eng.thr[i])
        h = self.eng.history(self.k, 168)
        mp = h["mask_past"][i].astype(bool)
        last = float(h["h_past"][i][mp][-1]) if mp.any() else None
        last_age = int(len(mp) - 1 - np.where(mp)[0][-1]) if mp.any() else None
        return self._done("forecast", {"station": station}, {
            "station": station, "horizon_h": self.eng.L, "scenario": SCENARIO_Q0,
            "forecast_peak_cm": r2(peak), "peak_lead_h": lead,
            "threshold_cm": r2(thr), "threshold_definition": THRESHOLD_DEF,
            "margin_cm": d2(peak, thr), "model_warning": bool(peak - thr >= 0),
            "last_measured_cm": None if last is None else r2(last),
            "since_last_measurement_h": last_age,
            "evidence": {"forecast": self.evidence("q0_forecast"), "threshold": self.evidence("threshold")},
            "_raw": {"peak": peak, "thr": thr}})

    def drivers(self, station: str) -> Dict:
        i = self._i(station)
        g = lambda key: float(self.wa[key][i])
        phi = {"rain_forecast": g("phi_R"), "surge_held": g("phi_S"), "tide_range": g("phi_T")}
        top = max(phi, key=lambda n: abs(phi[n]))
        thr = float(self.eng.thr[i])
        peak, _ = self._peak(i, self.wa["q0_pred"])
        return self._done("drivers", {"station": station}, {
            "station": station,
            "what_this_is": ("exact Shapley contributions (cm) of three drivers to the forecast peak margin, against a "
                             "reference with no rain, no surge and the tide rescaled to its training-median range; "
                             "history and operations are the same in every case"),
            "reference_margin_cm": r2(g("v_empty") - thr),
            "contributions_cm": {n: r2(v) for n, v in phi.items()},
            "largest_contribution": top,
            "rain_surge_interaction_cm": r2(g("I_RS")),
            "margin_cm": d2(peak, thr),
            "evidence": {"rain_forecast": self.evidence("phi_R"), "surge_held": self.evidence("phi_S"),
                         "tide_range": self.evidence("phi_T"), "reference": self.evidence("v_empty")},
            "_raw": {**phi, "v_empty": g("v_empty"), "check": g("check")}})

    def more_rain(self, station: str, mm: float) -> Dict:
        i = self._i(station)
        mm_req = float(mm)
        mm_used = float(np.clip(mm_req, 0.0, self.eng.A_max))
        base, _ = self._peak(i, self.wa["q0_pred"])
        new, lead = self._peak(i, self.eng.added_rain_forecast(self.k, mm_used))
        thr = float(self.eng.thr[i])
        return self._done("more_rain", {"station": station, "mm": mm_req}, {
            "station": station, "added_rain_mm": r1(mm_used),
            "clipped_to_range": bool(mm_used != mm_req), "allowed_range_mm": [0.0, r1(self.eng.A_max)],
            "storm": "one 24-h storm shape added at every rain gauge, starting at the issue time, on top of the forecast",
            "peak_before_cm": r2(base), "peak_after_cm": r2(new), "peak_change_cm": d2(new, base),
            "lead_after_h": lead, "model_warning_after": bool(new - thr >= 0), "threshold_cm": r2(thr),
            "evidence": self.evidence("added_rain"),
            "_raw": {"base": base, "new": new}})

    def rain_to_threshold(self, station: str) -> Dict:
        i = self._i(station)
        a, st = float(self.wa["A_star"][i]), int(self.wa["A_status"][i])
        if a == 0.0:                                     # crosses with no added rain (cf_grid first == 0)
            status = "already_at_threshold"
        elif st == 0:
            status = "found"
        elif st == 1:
            status = "not_within_range"
        else:
            status = "non_monotone"
        return self._done("rain_to_threshold", {"station": station}, {
            "station": station, "status": status,
            "rain_needed_mm": None if not np.isfinite(a) else r1(a),
            "what_this_is": ("smallest added 24-h rain (same storm shape at every gauge, surge and operations held) that "
                             "lifts the model's 48-h peak to 1 cm above the threshold; searched on 41 amounts"),
            "search_range_mm": [0.0, r1(self.eng.A_max)],
            "evidence": self.evidence("astar"),
            "_raw": {"A_star": a, "A_status": st}})

    def higher_sea(self, station: str, cm: float) -> Dict:
        i = self._i(station)
        lo, hi = self.eng.s_range
        cm_req = float(cm)
        base, _ = self._peak(i, self.wa["q0_pred"])
        new, lead = self._peak(i, self.eng.pred_edit(self.k, add_surge_cm=cm_req))
        thr = float(self.eng.thr[i])
        return self._done("higher_sea", {"station": station, "cm": cm_req}, {
            "station": station, "added_sea_level_cm": r1(cm_req),
            "how": "storm surge raised by this amount at the tide gauges, reached over the first 6 h and held for 48 h",
            "within_training_range": bool(lo <= cm_req <= hi),
            "training_range_of_48h_surge_change_cm": [r1(lo), r1(hi)],
            "peak_before_cm": r2(base), "peak_after_cm": r2(new), "peak_change_cm": d2(new, base),
            "lead_after_h": lead, "model_warning_after": bool(new - thr >= 0), "threshold_cm": r2(thr),
            "evidence": self.evidence("higher_sea"),
            "_raw": {"base": base, "new": new}})

    def operate(self, station: str, asset: str, setting: str) -> Dict:
        i = self._i(station)
        if asset not in self.eng.ctrl_by_name:
            raise KeyError(f"unknown gate or pump {asset!r}; use station_info to list the nearest ones")
        if setting not in SETTINGS:
            raise KeyError(f"setting must be one of {list(SETTINGS)}")
        c = self.eng.ctrl_by_name[asset]
        val = c[setting]
        held = self.eng.held_ctrl(self.k, c["idx"])
        base, _ = self._peak(i, self.wa["q0_pred"])
        new, lead = self._peak(i, self.eng.pred_edit(self.k, ctrl_set=(c["idx"], val)))
        thr = float(self.eng.thr[i])
        return self._done("operate", {"station": station, "asset": asset, "setting": setting}, {
            "station": station, "asset": asset, "asset_type": c["type"],
            "setting": SETTINGS[setting], "command_units": "fraction of the training-period maximum command",
            "held_command_frac": r2(held), "new_command_frac": r2(val), "for_hours": self.eng.L,
            "peak_before_cm": r2(base), "peak_after_cm": r2(new), "peak_change_cm": d2(new, base),
            "lead_after_h": lead, "model_warning_after": bool(new - thr >= 0), "threshold_cm": r2(thr),
            "note": "a simulated outcome of the model, shown as information; not an operating instruction",
            "evidence": self.evidence("operate"),
            "_raw": {"base": base, "new": new, "held": held, "val": val}})

    def station_info(self, station: str) -> Dict:
        i = self._i(station)
        g = self.eng.graph
        near = self.eng.nearest_controls(station)[:4]
        return self._done("station_info", {"station": station}, {
            "station": station, "lon": r2(g.state_lon[i]), "lat": r2(g.state_lat[i]),
            "threshold_cm": r2(float(self.eng.thr[i])), "threshold_definition": THRESHOLD_DEF,
            "stage_units": "cm (SF2Bench stage in feet x 30.48)",
            "measured_training_hours": int(self.eng.train_measured_hours[i]),
            "nearest_gates_and_pumps": [{"asset": c["name"], "type": c["type"], "links_away": c["hops"],
                                         "training_range_of_command_frac": [r2(c["p1"]), r2(c["p99"])]} for c in near]})

    def history(self, station: str, hours: int = 48) -> Dict:
        i = self._i(station)
        hours = int(np.clip(hours, 1, 168))
        h = self.eng.history(self.k, hours)
        x, m = h["h_past"][i], h["mask_past"][i].astype(bool)
        xm = x[m]
        return self._done("history", {"station": station, "hours": hours}, {
            "station": station, "back_h": hours, "measured_hours": int(m.sum()),
            "min_cm": r2(xm.min()) if m.any() else None, "max_cm": r2(xm.max()) if m.any() else None,
            "last_measured_cm": r2(xm[-1]) if m.any() else None,
            "change_over_period_cm": r2(xm[-1] - xm[0]) if m.sum() >= 2 else None,
            "note": "measured hours only; hours the benchmark filled are left out"})

    # ------------------------------------------------------------------ window-level helpers (not LLM tools)
    def target_station(self) -> str:
        """The eligible station whose q0 forecast peak is closest to its threshold (smallest |margin|) under this
        architecture (the page's default station)."""
        ok = self.eng.eligible(self.k)
        r = np.where(ok, np.abs(self.wa["r_q0"]), np.inf)
        return self.eng.water_names[int(np.argmin(r))]


TOOL_NAMES = ("forecast", "drivers", "more_rain", "rain_to_threshold", "higher_sea", "operate", "station_info", "history")
