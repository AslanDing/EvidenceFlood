"""The four scenario forecasters of the paper and the persistence baseline.

Every model takes the same batch (data.WindowDataset) and returns {"pred": stage forecast in cm, [B, n_state, Lout]}.
The inputs are the same series for every model (build_inputs), so the information set is identical by construction.

    Scenario GNN             GraphConvNet   every series is a node; 3 mean-aggregation message-passing layers and a
                                            one-shot head of level offsets from the last observation.
    Hybrid forecaster        WM3            a transformer + message-passing encoder emits level offsets; an open-loop
                                            physical flux model (WM2's edge laws, head differences frozen at the issue
                                            time, forcing varying over the horizon) adds a relaxed displacement.
    Physics + state residual WM2(residual)  hour-by-hour water balance on the flux graph plus a bounded learned
                                            residual that sees only the stage history and the rolled state.
    Physics-only             WM2            the same water balance without any learned residual.

Water balance of WM2, rolled out hour by hour:

    h_i(t+1) = h_i(t) + guard( [ sum_e f_{e->i}(t) + q_rain_i(t) ] / A_i(h_i)  +  s_i(t) )

    canal / seep / gw / tide edges : f = K_e * psi_e(h_a - h_b + b_e)                    psi odd and monotone
    gate edges                     : f = opening(t) * K_e * psi_e(h_a - relu(h_b - z_e) + b_e)    (sill drop z_e)
    ustruct edges                  : f = sigmoid(c_e) * K_e * psi_e(...)                (structure without control data)
    pump edges                     : f = pump(t) * C_e * dir_e                           dir_e in [-1, 1]
    rain                           : linear-reservoir catchment store per node, warmed up on the past rain
    tide                           : imposed stage on the tide nodes (boundary, never predicted)
    guard                          : 30 cm/h * tanh(dh / 30 cm/h), the rate bound
    residual s_i                   : |s| <= 1 cm/h (Physics + state residual only)

Conservation is structural (f leaves a and enters b) and so is direction (the sign of psi is the sign of the head
difference). There are no physics loss terms.

Implementation note: parameters and buffers are created in the order of the original research code, including a few
modules that the forward pass does not use (marked "kept for checkpoint compatibility"), so that the checkpoints of
the paper load with strict=True and an untrained copy built with the same seed gets the same initial weights.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .graph import KIND_ID, FluxGraph
from .names import MODEL_NAMES

# fixed hyperparameters of the physical edge model (shared by the three physics-based forecasters)
PSI_EPS = 0.1                     # psi(x) = sign(x) ((|x| + eps)^alpha - eps^alpha)
GUARD_CM = 30.0                   # rate bound (cm/h)
FLUX_MAX = 20.0                   # soft per-edge flux bound (cm-equivalent per hour)
K_INIT = {"canal": 0.05, "gate": 0.01, "pump": 0.0, "ustruct": 0.05, "seep": 0.005, "gw": 0.005, "tide": 0.05}
# learned residual of the Physics + state residual model
D_SLOW, RESID_HIDDEN, S_MAX_CM = 16, 32, 1.0
# Hybrid forecaster encoder
D_ENC, ENC_LAYERS, RELAX_INIT_H = 128, 4, 6.0
TF_HEADS, TF_LAYERS, TF_PATCH = 4, 2, 6
# Scenario GNN
D_GNN, GNN_LAYERS = 96, 3


# ----------------------------------------------------------------------------- stats shared by all models
class Stats(nn.Module):
    """Training-period statistics in graph order (buffers, so they travel with the checkpoint)."""

    def __init__(self, data, graph: FluxGraph):
        super().__init__()
        wi = [data.index_of("WATER", n) for n in graph.water_names]
        ei = [data.index_of("WELL", n) for n in graph.well_names]
        sm = np.concatenate([data.stats["WATER"]["mean"][wi], data.stats["WELL"]["mean"][ei]])
        ss = np.concatenate([data.stats["WATER"]["std"][wi], data.stats["WELL"]["std"][ei]])
        self.register_buffer("state_mean", torch.tensor(sm, dtype=torch.float32))
        self.register_buffer("state_std", torch.tensor(ss, dtype=torch.float32))
        for q in ("p90", "p95", "p99"):
            v = np.concatenate([data.stats["WATER"][q][wi], data.stats["WELL"][q][ei]])
            self.register_buffer(q, torch.tensor(v, dtype=torch.float32))
        cm, cs = [], []
        for name, t in zip(graph.ctrl_names, graph.ctrl_types):
            i = data.index_of(t, name)
            cm.append(data.stats[t]["mean"][i])
            cs.append(data.stats[t]["std"][i])
        self.register_buffer("ctrl_mean", torch.tensor(np.array(cm, np.float32)))
        self.register_buffer("ctrl_std", torch.tensor(np.array(cs, np.float32)))
        ri = [data.index_of("RAIN", n) for n in graph.rain_names]
        i0, i1 = data.periods["train"]
        rain_tr = data.series["RAIN"][ri][:, i0:i1] if ri else np.zeros((0, 1), np.float32)
        rs = np.percentile(rain_tr, 99, axis=1) if ri else np.zeros(0)
        rs = np.where(rs > 1e-6, rs, 1.0)
        self.register_buffer("rain_scale", torch.tensor(rs, dtype=torch.float32))     # training p99 per gauge
        self.register_buffer("tide_mean", torch.tensor(data.tide_stats["mean"], dtype=torch.float32))
        self.register_buffer("tide_std", torch.tensor(data.tide_stats["std"], dtype=torch.float32))
        self.n_water = graph.n_water

    def norm_rain(self, x: torch.Tensor) -> torch.Tensor:
        """[B, Nr, L] rain -> neural input scaling: rain / training p99 (a dry hour is exactly 0)."""
        return x / self.rain_scale[None, :, None]

    def numpy_stats(self) -> Dict[str, np.ndarray]:
        return {"mean": self.state_mean.cpu().numpy(), "std": self.state_std.cpu().numpy(),
                "p90": self.p90.cpu().numpy(), "p95": self.p95.cpu().numpy(), "p99": self.p99.cpu().numpy()}


def build_inputs(batch: Dict[str, torch.Tensor], st: Stats, future_rain: bool):
    """The one information set every neural encoder sees: xp [B, N_all, Lin] and xf [B, N_exo, Lout], z-scored.
    Row order: state, control, rain, tide."""
    zp = (batch["h_past"] - st.state_mean[None, :, None]) / st.state_std[None, :, None]
    cp = (batch["ctrl_past"] - st.ctrl_mean[None, :, None]) / st.ctrl_std[None, :, None]
    rp = st.norm_rain(batch["rain_past"])
    tide_p = batch["astro_past"] + batch["surge_past"]
    tp = (tide_p - st.tide_mean[None, :, None]) / st.tide_std[None, :, None]
    xp = torch.cat([zp, cp, rp, tp], 1)
    cf = (batch["ctrl_future"] - st.ctrl_mean[None, :, None]) / st.ctrl_std[None, :, None]
    rf = st.norm_rain(batch["rain_future"])
    if not future_rain:
        rf = torch.zeros_like(rf)          # a constant channel: the model cannot read anything from it
    tide_f = batch["astro_future"] + batch["surge_future"]
    tf = (tide_f - st.tide_mean[None, :, None]) / st.tide_std[None, :, None]
    xf = torch.cat([cf, rf, tf], 1)
    return xp, xf


def apply_info_set(batch: Dict[str, torch.Tensor], ctrl_mode: str, surge_mode: str) -> Dict[str, torch.Tensor]:
    """Information set of the gate/pump commands and of the storm surge (the astronomical tide is always known).
        full : realized future values (what a scenario-input model is trained with)
        hold : the last observed value repeated over the horizon (what is known at issue time)"""
    b = batch
    if ctrl_mode == "hold" and batch["ctrl_past"].shape[1] != 0:
        b = dict(b)
        b["ctrl_future"] = batch["ctrl_past"][:, :, -1:].expand(-1, -1, batch["ctrl_future"].shape[2])
    elif ctrl_mode not in ("full", "hold"):
        raise ValueError(ctrl_mode)
    if surge_mode == "hold":
        b = dict(b)
        b["surge_future"] = batch["surge_past"][:, :, -1:].expand(-1, -1, batch["surge_future"].shape[2])
    elif surge_mode != "full":
        raise ValueError(surge_mode)
    return b


def z_to_cm(z: torch.Tensor, st: Stats) -> torch.Tensor:
    return z * st.state_std[None, :, None] + st.state_mean[None, :, None]


def _inv_softplus(y: float) -> float:
    return math.log(math.expm1(max(y, 1e-3)))


def anchored(z_delta: torch.Tensor, xp: torch.Tensor, Ns: int) -> torch.Tensor:
    """Forecast = last observed z + network output."""
    return z_delta + xp[:, :Ns, -1:]


def _full_series(xp, xf, N, Ns, Lin, Lout):
    """[B, N, Lin+Lout, 2]: channel 0 = value (0 where unknown), channel 1 = known flag."""
    B = xp.shape[0]
    full = torch.zeros(B, N, Lin + Lout, device=xp.device)
    full[:, :, :Lin] = xp
    full[:, Ns:, Lin:] = xf
    known = torch.zeros_like(full)
    known[:, :, :Lin] = 1.0
    known[:, Ns:, Lin:] = 1.0
    return torch.stack([full, known], -1)


def _series_edges(graph: FluxGraph):
    """Undirected message-passing edges over every series (state, control, rain, tide): the flux-graph edges between
    state / tide nodes, control -> both ends of its structure, rain gauge -> each state node it feeds."""
    Ns, Nc, Nr, G = graph.n_state, len(graph.ctrl_names), len(graph.rain_names), graph.n_tide
    src, dst = [], []

    def add(u, v):
        src.extend([u, v])
        dst.extend([v, u])
    for e in graph.edges:
        a = e.a if e.a < Ns else (Ns + Nc + Nr + (e.a - Ns) if e.a < Ns + G else None)
        b = e.b if e.b < Ns else (Ns + Nc + Nr + (e.b - Ns) if e.b < Ns + G else None)
        if a is not None and b is not None:
            add(a, b)
        if e.ctrl_idx >= 0:
            for x in (a, b):
                if x is not None:
                    add(Ns + e.ctrl_idx, x)
    rw = graph.rain_w
    for i in range(Ns):
        for j in np.where(rw[i] > 0)[0]:
            add(Ns + Nc + int(j), i)
    return src, dst


# ----------------------------------------------------------------------------- Scenario GNN
class GraphConvNet(nn.Module):
    """Scenario GNN: every series is a node, 3 mean-aggregation message-passing layers, one-shot head."""

    def __init__(self, graph: FluxGraph, st: Stats, Lin: int, Lout: int, future_rain: bool = True,
                 d: int = D_GNN, layers: int = GNN_LAYERS):
        super().__init__()
        self.st, self.future_rain = st, future_rain
        Ns, Nc, Nr, G = graph.n_state, len(graph.ctrl_names), len(graph.rain_names), graph.n_tide
        self.N, self.Ns, self.Lout = Ns + Nc + Nr + G, Ns, Lout
        src, dst = _series_edges(graph)
        self.register_buffer("es", torch.tensor(src, dtype=torch.long))
        self.register_buffer("ed", torch.tensor(dst, dtype=torch.long))
        deg = torch.zeros(self.N)
        deg.index_add_(0, self.ed, torch.ones(len(dst)))
        self.register_buffer("deg", deg.clamp(min=1))
        self.register_buffer("ntype", torch.tensor([0] * Ns + [1] * Nc + [2] * Nr + [3] * G, dtype=torch.long))
        self.past_enc = nn.Sequential(nn.Linear(Lin, d), nn.ReLU(), nn.Linear(d, d))
        self.fut_enc = nn.Sequential(nn.Linear(Lout, d), nn.ReLU(), nn.Linear(d, d))
        self.type_emb = nn.Embedding(4, d)
        self.proj = nn.Linear(d, d)
        self.layers = nn.ModuleList([nn.Linear(2 * d, d) for _ in range(layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(d) for _ in range(layers)])
        self.head = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, Lout))
        self.ctrl_mode, self.surge_mode = "full", "full"

    def _encode(self, xp, xf):
        B = xp.shape[0]
        xf_full = torch.zeros(B, self.N, xf.shape[2], device=xp.device)
        xf_full[:, self.Ns:] = xf
        e = self.past_enc(xp) + self.fut_enc(xf_full) + self.type_emb(self.ntype)[None]
        e = self.proj(e)
        for lin, norm in zip(self.layers, self.norms):
            agg = torch.zeros_like(e)
            agg.index_add_(1, self.ed, e.index_select(1, self.es))
            agg = agg / self.deg.view(1, -1, 1)
            e = norm(e + torch.relu(lin(torch.cat([e, agg], -1))))
        return e

    def forward(self, batch, **kw):
        batch = apply_info_set(batch, self.ctrl_mode, self.surge_mode)
        xp, xf = build_inputs(batch, self.st, self.future_rain)
        e = self._encode(xp, xf)
        z = self.head(e[:, :self.Ns])
        return {"pred": z_to_cm(anchored(z, xp, self.Ns), self.st)}


class Persistence(nn.Module):
    """Repeats the last observation over the horizon."""

    def __init__(self, Lout):
        super().__init__()
        self.Lout = Lout
        self.ctrl_mode, self.surge_mode = "full", "full"

    def forward(self, batch, **kw):
        return {"pred": batch["h_past"][:, :, -1:].expand(-1, -1, self.Lout)}


# ----------------------------------------------------------------------------- physics-based forecasters
@dataclass
class PhysicsConfig:
    """The options that differ between the three physics-based forecasters (models.MODEL_SPECS sets them)."""
    residual: bool = False          # True: Physics + state residual
    future_rain: bool = True        # the model reads the future rain of the batch (scenario input)
    freeze_pump_dir: bool = False   # Hybrid: pump direction pinned by the station naming (_H suction, _T discharge)
    struct_head: str = "sill"       # "sill": gate / ustruct discharge psi(h_a - relu(h_b - z_e) + b); "diff": psi(h_a - h_b + b)
    alpha_lo: float = 0.25          # psi exponent alpha_e = lo + (hi - lo) sigmoid(raw_e), initialised at 1.0
    alpha_hi: float = 1.5


class SlowEncoder(nn.Module):
    """Per node: attention over the past Lin hours of the z-scored stage -> embedding z_i for the residual.
    The second input channel is always zero in the paper's model (kept for checkpoint compatibility)."""

    def __init__(self, n_state: int, Lin: int, d: int):
        super().__init__()
        self.node_emb = nn.Parameter(torch.randn(n_state, d) * 0.05)
        self.lag_emb = nn.Parameter(torch.randn(Lin, d) * 0.05)
        self.val = nn.Linear(2, d)
        self.query = nn.Linear(d, d)
        self.out = nn.Linear(d, d)

    def forward(self, zp: torch.Tensor) -> torch.Tensor:
        x = torch.stack([zp, torch.zeros_like(zp)], -1)            # [B, Ns, Lin, 2]
        v = self.val(x) + self.lag_emb[None, None]                  # [B, Ns, Lin, d]
        q = self.query(self.node_emb)[None, :, None, :]             # [1, Ns, 1, d]
        att = torch.softmax((v * q).sum(-1) / math.sqrt(v.shape[-1]), dim=-1)   # [B, Ns, Lin]
        z = (att.unsqueeze(-1) * v).sum(2)                          # [B, Ns, d]
        return torch.tanh(self.out(z) + self.node_emb[None])


class GraphResidEncoder(nn.Module):
    """Encoder of the Hybrid forecaster: per series, 6-h patches of the [past | future-exogenous] series are the
    tokens of a small transformer (weights shared over series, mean-pooled), followed by mean-aggregation message
    passing over every series; the state-node embeddings are returned (tanh)."""

    def __init__(self, graph: FluxGraph, st: Stats, Lin: int, Lout: int, d: int = D_ENC, layers: int = ENC_LAYERS,
                 future_rain: bool = True, tf_heads: int = TF_HEADS, tf_layers: int = TF_LAYERS, tf_patch: int = TF_PATCH):
        super().__init__()
        self.st, self.future_rain = st, future_rain
        self.Lin, self.Lout, self.d = Lin, Lout, d
        Ns, Nc, Nr, G = graph.n_state, len(graph.ctrl_names), len(graph.rain_names), graph.n_tide
        self.N, self.Ns = Ns + Nc + Nr + G, Ns
        src, dst = _series_edges(graph)
        self.register_buffer("es", torch.tensor(src, dtype=torch.long))
        self.register_buffer("ed", torch.tensor(dst, dtype=torch.long))
        deg = torch.zeros(self.N)
        deg.index_add_(0, self.ed, torch.ones(len(dst)))
        self.register_buffer("deg", deg.clamp(min=1))
        self.register_buffer("ntype", torch.tensor([0] * Ns + [1] * Nc + [2] * Nr + [3] * G, dtype=torch.long))
        # past_enc / fut_enc are not used in the forward pass (kept for checkpoint compatibility and initialisation)
        self.past_enc = nn.Sequential(nn.Linear(Lin, d), nn.ReLU(), nn.Linear(d, d))
        self.fut_enc = nn.Sequential(nn.Linear(Lout, d), nn.ReLU(), nn.Linear(d, d))
        self.type_emb = nn.Embedding(4, d)
        self.proj = nn.Linear(d, d)
        self.layers = nn.ModuleList([nn.Linear(2 * d, d) for _ in range(layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(d) for _ in range(layers)])
        L = Lin + Lout
        assert L % tf_patch == 0, (L, tf_patch)
        self.patch, self.n_tok = int(tf_patch), L // int(tf_patch)
        self.tf_inp = nn.Linear(2 * self.patch, d)
        self.tf_pos = nn.Parameter(torch.randn(1, self.n_tok, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, int(tf_heads), d * 4, batch_first=True, dropout=0.0)
        self.tf_enc = nn.TransformerEncoder(layer, int(tf_layers))

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        xp, xf = build_inputs(batch, self.st, self.future_rain)
        B = xp.shape[0]
        s = _full_series(xp, xf, self.N, self.Ns, self.Lin, self.Lout)          # [B, N, L, 2]
        s = s.reshape(B, self.N, self.n_tok, self.patch * 2)                     # 6-h patches as tokens
        h = self.tf_inp(s) + self.tf_pos[:, None] + self.type_emb(self.ntype)[None, :, None, :]
        h = self.tf_enc(h.reshape(B * self.N, self.n_tok, self.d)).mean(1).view(B, self.N, self.d)
        e = self.proj(h)
        for lin, norm in zip(self.layers, self.norms):
            agg = torch.zeros_like(e)
            agg.index_add_(1, self.ed, e.index_select(1, self.es))
            agg = agg / self.deg.view(1, -1, 1)
            e = norm(e + torch.relu(lin(torch.cat([e, agg], -1))))
        return torch.tanh(e[:, :self.Ns])


class WM2(nn.Module):
    """Water balance on the flux graph, rolled out hour by hour (Physics-only; Physics + state residual with
    cfg.residual).  Also the physical edge model inside the Hybrid forecaster (WM3.phys), whose rollout is unused."""

    def __init__(self, graph: FluxGraph, st: Stats, Lin: int, Lout: int, cfg: PhysicsConfig):
        super().__init__()
        self.cfg, self.st, self.Lin, self.Lout = cfg, st, Lin, Lout
        self.Ns, self.G, self.n_ext = graph.n_state, graph.n_tide, graph.n_ext
        self.n_stage = graph.n_stage
        E = len(graph.edges)
        self.E = E
        ea = torch.tensor([e.a for e in graph.edges], dtype=torch.long)
        eb = torch.tensor([e.b for e in graph.edges], dtype=torch.long)
        kind = torch.tensor([KIND_ID[e.kind] for e in graph.edges], dtype=torch.long)
        cidx = torch.tensor([max(e.ctrl_idx, 0) for e in graph.edges], dtype=torch.long)
        self.register_buffer("ea", ea)
        self.register_buffer("eb", eb)
        self.register_buffer("kind", kind)
        self.register_buffer("cidx", cidx)
        self.register_buffer("is_gate", kind == KIND_ID["gate"])
        self.register_buffer("is_pump", kind == KIND_ID["pump"])
        self.register_buffer("is_ustruct", kind == KIND_ID["ustruct"])
        self.register_buffer("is_tide", kind == KIND_ID["tide"])
        # kept for checkpoint compatibility (unused)
        self.register_buffer("gateable", (kind == KIND_ID["canal"]) | (kind == KIND_ID["seep"]) | (kind == KIND_ID["gw"]))
        self.register_buffer("rain_w", torch.tensor(graph.rain_w, dtype=torch.float32))
        self.n_ctrl = len(graph.ctrl_names)
        # ---- physical parameters
        k0 = torch.tensor([K_INIT[e.kind] if K_INIT[e.kind] > 0 else 1.0 for e in graph.edges])
        self.logK = nn.Parameter(torch.log(k0))
        # b_e starts at minus the training-mean head difference on canal / seep / gw / tide edges (so the flux is ~0 at
        # mean conditions and the untrained model behaves like persistence) and at 0 on structure edges.
        mean_stage = torch.cat([st.state_mean.detach().cpu(), st.tide_mean.detach().cpu(),
                                torch.tensor(graph.ext_init_cm, dtype=torch.float32)])
        b0 = -(mean_stage[ea] - mean_stage[eb])
        is_struct = torch.tensor([e.kind in ("gate", "pump", "ustruct") for e in graph.edges])
        b0 = torch.where(is_struct, torch.zeros_like(b0), b0)
        self.b = nn.Parameter(b0.clone())
        self.logA = nn.Parameter(torch.zeros(self.Ns))                 # stage-dependent storage area
        self.area_slope = nn.Parameter(torch.zeros(self.Ns))
        self.log_a_rain = nn.Parameter(torch.full((self.Ns,), math.log(5.0)))
        self.log_tau = nn.Parameter(torch.full((self.Ns,), math.log(24.0)))   # catchment store time constant (h)
        a0 = (1.0 - cfg.alpha_lo) / (cfg.alpha_hi - cfg.alpha_lo)        # alpha starts at 1.0 whatever the range
        a0 = min(max(a0, 1e-3), 1 - 1e-3)
        self.alpha_raw = nn.Parameter(torch.full((E,), math.log(a0 / (1 - a0))))      # one exponent per edge
        self.logC = nn.Parameter(torch.full((E,), math.log(3.0)))
        pd = torch.tensor([2.0 if e.pump_dir_known else 0.0 for e in graph.edges])
        self.pump_dir_param = nn.Parameter(pd)
        self.register_buffer("pump_dir_labelled",
                             torch.tensor([bool(e.pump_dir_known) for e in graph.edges]), persistent=False)
        self.ustruct_logit = nn.Parameter(torch.zeros(E))
        self.register_buffer("drop_fixed", torch.tensor([float(getattr(e, "drop_cm", 0.0)) for e in graph.edges]), persistent=False)
        self.register_buffer("drop_known", torch.tensor([bool(getattr(e, "drop_known", 0)) for e in graph.edges]), persistent=False)
        self.register_buffer("is_struct_head", (kind == KIND_ID["gate"]) | (kind == KIND_ID["ustruct"]), persistent=False)
        self.drop_raw = nn.Parameter(torch.full((E,), _inv_softplus(1e-3))) if cfg.struct_head == "sill" else None
        self.ext_stage = nn.Parameter(torch.tensor(graph.ext_init_cm, dtype=torch.float32)) if self.n_ext else None
        # ---- learned residual (Physics + state residual)
        self.slow = SlowEncoder(self.Ns, Lin, D_SLOW) if cfg.residual else None
        # input: [z_i (D_SLOW), z-scored rolled state (1), 4 zero channels kept for checkpoint compatibility]
        self.resid = nn.Sequential(nn.Linear(D_SLOW + 5, RESID_HIDDEN), nn.Tanh(), nn.Linear(RESID_HIDDEN, 1)) \
            if cfg.residual else None
        self.ctrl_mode, self.surge_mode = "full", "full"

    # ---- pieces
    def alpha(self) -> torch.Tensor:
        lo, hi = self.cfg.alpha_lo, self.cfg.alpha_hi
        return lo + (hi - lo) * torch.sigmoid(self.alpha_raw)

    def drop(self) -> torch.Tensor:
        """[E] sill drop z_e (cm): the measured value where known, softplus(raw) elsewhere."""
        if self.drop_raw is None:
            return self.drop_fixed
        return torch.where(self.drop_known, self.drop_fixed, F.softplus(self.drop_raw))

    def psi(self, x: torch.Tensor) -> torch.Tensor:
        a = self.alpha()[None]
        return torch.sign(x) * ((x.abs() + PSI_EPS) ** a - PSI_EPS ** a)

    def area(self, h_in: torch.Tensor) -> torch.Tensor:
        """[B, Ns] effective storage area (dimensionless multiplier of the volume -> stage conversion)."""
        z = (h_in - self.st.state_mean[None]) / self.st.state_std[None]
        return F.softplus(self.logA[None] + self.area_slope[None] * z) + 1e-3

    @staticmethod
    def guard(dh: torch.Tensor) -> torch.Tensor:
        return GUARD_CM * torch.tanh(dh / GUARD_CM)

    def pump_dir(self) -> torch.Tensor:
        pdir = torch.tanh(self.pump_dir_param)
        if self.cfg.freeze_pump_dir:
            pdir = torch.where(self.pump_dir_labelled, torch.ones_like(pdir), pdir)
        return pdir

    def step_flux(self, stage: torch.Tensor, ctrl_t: torch.Tensor) -> torch.Tensor:
        """stage [B, n_stage] cm (state | tide | ext); ctrl_t [B, n_ctrl]. Returns the flux a -> b per edge [B, E]."""
        ha = stage[:, self.ea]
        hb = stage[:, self.eb]
        if self.cfg.struct_head == "sill":
            hb = torch.where(self.is_struct_head[None], torch.relu(hb - self.drop()[None]), hb)
        dh = ha - hb + self.b[None]
        f = torch.exp(self.logK)[None] * self.psi(dh)
        c = ctrl_t[:, self.cidx] if self.n_ctrl else torch.zeros_like(f)
        f = torch.where(self.is_gate[None], f * c, f)
        f = torch.where(self.is_ustruct[None], f * torch.sigmoid(self.ustruct_logit)[None], f)
        pump = torch.exp(self.logC)[None] * c * self.pump_dir()[None]
        f = torch.where(self.is_pump[None], pump, f)
        return FLUX_MAX * torch.tanh(f / FLUX_MAX)

    def _rain_store(self, batch, B, dev):
        """Walk the observed past rain once to warm up the linear-reservoir store. Returns (store, decay, tau)."""
        if self.rain_w.shape[1] == 0:
            return None, None, None
        tau = torch.exp(self.log_tau).clamp(min=2.0)[None]
        decay = 1.0 - 1.0 / tau
        S = torch.zeros(B, self.Ns, device=dev)
        a_rain = torch.exp(self.log_a_rain)
        rp = torch.einsum("nr,brl->bnl", self.rain_w, batch["rain_past"])
        for k in range(batch["rain_past"].shape[2]):
            S = S * decay + a_rain[None] * rp[:, :, k]
        return S, decay, tau

    def forward(self, batch: Dict[str, torch.Tensor], teacher_force: bool = False, **kw) -> Dict[str, torch.Tensor]:
        batch = apply_info_set(batch, self.ctrl_mode, self.surge_mode)
        h_past, h_obs = batch["h_past"], batch["h_future"]
        B, dev = h_past.shape[0], h_past.device
        ctrl = batch["ctrl_future"]
        tide = batch["astro_future"] + batch["surge_future"]
        rain = batch["rain_future"] if self.cfg.future_rain else torch.zeros_like(batch["rain_future"])
        a_rain = torch.exp(self.log_a_rain)
        ext = self.ext_stage[None].expand(B, -1) if self.n_ext else torch.zeros(B, 0, device=dev)
        z = None
        if self.slow is not None:
            zp = (h_past - self.st.state_mean[None, :, None]) / self.st.state_std[None, :, None]
            z = self.slow(zp)                                       # [B, Ns, d]
        has_rain = bool(self.rain_w.shape[1])
        rmix_f = torch.einsum("nr,brl->bnl", self.rain_w, rain) if has_rain else torch.zeros(B, self.Ns, self.Lout, device=dev)
        h = h_past[:, :, -1]
        S_store, decay, tau = self._rain_store(batch, B, dev)
        preds = []
        for t in range(self.Lout):
            h_in = h_obs[:, :, t - 1] if (teacher_force and t > 0) else h
            stage = torch.cat([h_in, tide[:, :, t], ext], 1)
            f = self.step_flux(stage, ctrl[:, :, t] if self.n_ctrl else torch.zeros(B, 0, device=dev))
            dV = torch.zeros(B, self.n_stage, device=dev, dtype=f.dtype)
            dV.index_add_(1, self.ea, -f)
            dV.index_add_(1, self.eb, f)
            dV = dV[:, :self.Ns]
            rmix_t = rmix_f[:, :, t]
            if S_store is not None:
                S_store = S_store * decay + a_rain[None] * rmix_t
                dV = dV + S_store / tau
            else:
                dV = dV + a_rain[None] * rmix_t
            dh_s = dV / self.area(h_in)
            if self.resid is not None:
                hz = ((h_in - self.st.state_mean[None]) / self.st.state_std[None]).unsqueeze(-1)
                zero4 = torch.zeros(B, self.Ns, 4, device=dev, dtype=hz.dtype)
                raw = self.resid(torch.cat([z, hz, zero4], -1)).squeeze(-1)
                s = S_MAX_CM * torch.tanh(raw)
            else:
                s = torch.zeros_like(dh_s)
            h = h_in + self.guard(dh_s + s)
            preds.append(h)
        return {"pred": torch.stack(preds, -1)}

    def physical_summary(self) -> Dict[str, object]:
        with torch.no_grad():
            K = torch.exp(self.logK)
            ape = self.alpha()
            out = {"alpha_by_kind": {k: float(ape[self.kind == i].mean()) for k, i in KIND_ID.items() if (self.kind == i).any()},
                   "K_by_kind": {}, "b_by_kind_cm": {}, "A_median": float(torch.exp(self.logA).median()),
                   "area_slope_median": float(self.area_slope.median()),
                   "a_rain_median": float(torch.exp(self.log_a_rain).median()),
                   "rain_tau_h_median": float(torch.exp(self.log_tau).median()),
                   "pump_dir": self.pump_dir()[self.is_pump].tolist(),
                   "pump_C": torch.exp(self.logC)[self.is_pump].tolist(),
                   "ustruct_open": torch.sigmoid(self.ustruct_logit)[self.is_ustruct].tolist(),
                   "ext_stage_cm": self.ext_stage.tolist() if self.ext_stage is not None else [],
                   "alpha_range": [self.cfg.alpha_lo, self.cfg.alpha_hi]}
            if self.cfg.struct_head == "sill" and self.is_struct_head.any():
                zd = self.drop()[self.is_struct_head]
                out["drop_cm"] = {"median": float(zd.median()), "min": float(zd.min()), "max": float(zd.max())}
            for k, i in KIND_ID.items():
                m = self.kind == i
                if m.any():
                    out["K_by_kind"][k] = {"median": float(K[m].median()), "min": float(K[m].min()), "max": float(K[m].max())}
                    out["b_by_kind_cm"][k] = {"median": float(self.b[m].median()), "min": float(self.b[m].min()), "max": float(self.b[m].max())}
        return out


class WM3(nn.Module):
    """Hybrid forecaster: predicts the whole horizon at once, no autoregressive rollout.

        h(t) = h_last + offset_head(t) + x(t)

    offset_head comes from the encoder over every series.  x is the physical displacement: the flux divergence of
    the edge model (WM2.step_flux) evaluated OPEN LOOP -- head differences frozen at the issue time while tide,
    gate/pump commands and the rain store vary over the horizon -- integrated with a per-node relaxation time T_i,
    dx/dt = guard(r(t)) - x / T_i.  Nothing the model predicts is fed back into the flux.
    """

    def __init__(self, graph: FluxGraph, st: Stats, Lin: int, Lout: int, cfg: PhysicsConfig):
        super().__init__()
        self.cfg, self.st, self.Lin, self.Lout = cfg, st, Lin, Lout
        self.Ns, self.G, self.n_ext = graph.n_state, graph.n_tide, graph.n_ext
        self.n_stage, self.n_ctrl = graph.n_stage, len(graph.ctrl_names)
        self.phys = WM2(graph, st, Lin, Lout, PhysicsConfig(residual=False, future_rain=cfg.future_rain,
                                                            freeze_pump_dir=cfg.freeze_pump_dir,
                                                            struct_head=cfg.struct_head,
                                                            alpha_lo=cfg.alpha_lo, alpha_hi=cfg.alpha_hi))
        self.enc = GraphResidEncoder(graph, st, Lin, Lout, future_rain=cfg.future_rain)
        self.head = nn.Sequential(nn.Linear(D_ENC, D_ENC), nn.ReLU(), nn.Linear(D_ENC, Lout))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)                       # starts at persistence + physics
        self.relax_raw = nn.Parameter(torch.full((self.Ns,), _inv_softplus(max(RELAX_INIT_H - 1.0, 1e-3))))
        self.ctrl_mode, self.surge_mode = "full", "full"

    def relax_h(self) -> torch.Tensor:
        return 1.0 + F.softplus(self.relax_raw)

    def _rain_source(self, batch, dev):
        """Linear-reservoir rain input per state node over the horizon, [B, Ns, Lout] in cm/h: a causal filter of
        the observed past rain and the future rain the model is given."""
        P = self.phys
        B = batch["h_past"].shape[0]
        if not P.rain_w.shape[1]:
            return torch.zeros(B, self.Ns, self.Lout, device=dev)
        a = torch.exp(P.log_a_rain)[None]
        rp = batch["rain_past"]
        rf = batch["rain_future"] if P.cfg.future_rain else torch.zeros_like(batch["rain_future"])
        r = torch.einsum("nr,brl->bnl", P.rain_w, torch.cat([rp, rf], 2))          # [B, Ns, Lin+Lout]
        tau = torch.exp(P.log_tau).clamp(min=2.0)[None]
        decay = 1.0 - 1.0 / tau
        S = torch.zeros(B, self.Ns, device=dev)
        outs = []
        for t in range(r.shape[2]):
            S = S * decay + a * r[:, :, t]
            if t >= self.Lin:
                outs.append(S / tau)
        return torch.stack(outs, 2)

    def forward(self, batch: Dict[str, torch.Tensor], **kw) -> Dict[str, torch.Tensor]:
        batch = apply_info_set(batch, self.ctrl_mode, self.surge_mode)
        P = self.phys
        h_past = batch["h_past"]
        B, dev, L = h_past.shape[0], h_past.device, self.Lout
        h_last = h_past[:, :, -1]                                                  # [B, Ns] the anchor
        off = self.head(self.enc(batch))                                           # [B, Ns, Lout] level offsets (cm)
        dh_head = off - torch.cat([torch.zeros_like(off[:, :, :1]), off[:, :, :-1]], 2)
        # ---- open-loop physics: head differences frozen at the anchor, forcing varies over the horizon
        tide = batch["astro_future"] + batch["surge_future"]                       # [B, G, Lout]
        parts = [h_last[:, :, None].expand(-1, -1, L), tide]
        if self.n_ext:
            parts.append(P.ext_stage[None, :, None].expand(B, -1, L))
        stage = torch.cat(parts, 1).permute(0, 2, 1).reshape(B * L, self.n_stage)
        ctrl = batch["ctrl_future"].permute(0, 2, 1).reshape(B * L, self.n_ctrl) if self.n_ctrl \
            else torch.zeros(B * L, 0, device=dev)
        f = P.step_flux(stage, ctrl)                                               # [B*Lout, E]
        dV = torch.zeros(B * L, self.n_stage, device=dev, dtype=f.dtype)
        dV.index_add_(1, P.ea, -f)
        dV.index_add_(1, P.eb, f)
        dV = dV[:, :self.Ns]
        area = P.area(h_last)[:, None, :].expand(-1, L, -1).reshape(B * L, self.Ns)
        dh_phys = (dV / area).reshape(B, L, self.Ns).permute(0, 2, 1) + self._rain_source(batch, dev)
        r = P.guard(dh_phys)                                                       # forcing rate, cm/h
        decay = torch.exp(-1.0 / self.relax_h())[None]                             # [1, Ns]
        x, xs = torch.zeros(B, self.Ns, device=dev, dtype=r.dtype), []
        for t in range(L):
            x = x * decay + r[:, :, t]
            xs.append(x)
        x = torch.stack(xs, 2)                                                     # physical displacement [B, Ns, Lout]
        pred = h_last[:, :, None] + torch.cumsum(dh_head, 2) + x
        return {"pred": pred}

    def physical_summary(self):
        out = self.phys.physical_summary()
        T = self.relax_h()
        out["relax_h"] = {"median": float(T.median()), "min": float(T.min()), "max": float(T.max())}
        return out


# ----------------------------------------------------------------------------- the four forecasters
# arch: the class (gconv = GraphConvNet, wm3 = WM3, wm2 = WM2); the PhysicsConfig options; the training settings that
# differ between models: lr (neural part), lr_phys (physical parameters) and the weight of the one-step teacher-forced
# loss that the rolled-out WM2 models add to their rollout loss.
MODEL_SPECS = {
    "scenario_gnn":     dict(arch="gconv", lr=5e-4),
    "hybrid":           dict(arch="wm3", residual=False, freeze_pump_dir=True, struct_head="diff",
                             alpha_lo=0.5, alpha_hi=1.5, lr=5e-4, lr_phys=0.01, tf_loss_weight=0.0),
    "physics_residual": dict(arch="wm2", residual=True, freeze_pump_dir=False, struct_head="sill",
                             alpha_lo=0.25, alpha_hi=1.5, lr=3e-3, lr_phys=0.01, tf_loss_weight=1.0),
    "physics_only":     dict(arch="wm2", residual=False, freeze_pump_dir=False, struct_head="sill",
                             alpha_lo=0.25, alpha_hi=1.5, lr=3e-3, lr_phys=0.01, tf_loss_weight=1.0),
}
assert tuple(MODEL_SPECS) == MODEL_NAMES
# parameter-name prefixes of the neural part (trained at lr) of each physics-based architecture; everything else is
# a physical parameter (trained at lr_phys)
NET_PREFIXES = {"wm2": ("slow.", "resid."), "wm3": ("enc.", "head.")}


def build_model(name: str, graph: FluxGraph, st: Stats, Lin: int, Lout: int, future_rain: bool = True,
                ctrl_mode: str = "full", surge_mode: str = "full") -> nn.Module:
    """name: one of MODEL_NAMES or "persistence".  ctrl_mode / surge_mode: the information set the model applies
    to every batch it is given (scripts that feed scenario batches set both to "full")."""
    if name == "persistence":
        m = Persistence(Lout)
    else:
        spec = MODEL_SPECS[name]
        if spec["arch"] == "gconv":
            m = GraphConvNet(graph, st, Lin, Lout, future_rain=future_rain)
        else:
            cfg = PhysicsConfig(residual=spec["residual"], future_rain=future_rain,
                                freeze_pump_dir=spec["freeze_pump_dir"], struct_head=spec["struct_head"],
                                alpha_lo=spec["alpha_lo"], alpha_hi=spec["alpha_hi"])
            m = WM2(graph, st, Lin, Lout, cfg) if spec["arch"] == "wm2" else WM3(graph, st, Lin, Lout, cfg)
    m.ctrl_mode, m.surge_mode = str(ctrl_mode), str(surge_mode)
    return m


# buffers that older checkpoints saved but that are now derived from the graph (dropped on load)
DERIVED_BUFFERS = ("tide_a", "tide_b", "tide_node", "nbr_mean", "tide_assign", "ctrl_assign")


def load_state(model: nn.Module, state_dict: Dict[str, torch.Tensor]) -> None:
    """Strict load, except for the graph-derived buffers listed in DERIVED_BUFFERS."""
    sd = {k: v for k, v in state_dict.items() if k.split(".")[-1] not in DERIVED_BUFFERS}
    model.load_state_dict(sd, strict=True)
