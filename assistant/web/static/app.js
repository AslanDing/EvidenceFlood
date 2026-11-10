/* Assistant page. Plain JS, Leaflet + Chart.js, light only. Every number shown comes from the server (one model, seed 42).
   Map: the model's own graph (canal links, gate/pump links, tide links, groundwater links) with the canal stations
   coloured by the margin of their forecast peak.  Chart: measured history, the issue-time forecast, the threshold and
   any number of added curves (driver re-runs and what-if results), each switched on from its card. */
"use strict";

const T = {
  zh: {
    ans: { forecast: "预报", threshold: "高水位阈值", rain_forecast: "降雨预报的贡献", surge_held: "保持的风暴潮的贡献",
      tide_range: "天文潮幅度的贡献", reference: "参照情形", more_rain: "多下雨（假设情景）", higher_sea: "海面抬高（假设情景）",
      operate: "闸泵设定（假设情景）", rain_to_threshold: "还差多少雨到阈值" },
    title: "复合洪水预报助手", subtitle: "迈阿密-戴德县运河 · 2019 年测试期回放 · 每个回答都标出证据等级",
    model: "预报模型", issueTime: "发布时刻（当地标准时间）", notable: "典型时刻", station: "运河站",
    rainK: "降雨最多", surgeK: "风暴潮最高",
    scen: "发布时刻情景：48 小时降雨预报（全区平均）{r} mm；风暴潮保持在 {s} cm；闸泵保持最后的设定",
    target: "当前最接近阈值的站",
    peak: "48 小时峰值", lead: "出现在 +{h} h", thr: "高水位阈值", thrSub: "训练期 2015–2017 的 95% 分位", margin: "距阈值",
    warn: "模型预警", yes: "是", no: "否",
    chartTitle: "{s} 的水位", tgHist: "显示 168 小时历史", tgObs: "事后实测（后见之明）", clearCurves: "清除添加的曲线",
    dsHist: "实测（发布前）", dsFc: "预报（发布时刻情景）", dsThr: "高水位阈值", dsObs: "事后实测（后见之明）",
    xlab: "距发布时刻的小时数（0 = 发布时刻）", ylab: "水位 (cm)", approx: "（≈ 预报，最大差 {d} cm）",
    chartNote: "蓝色底纹为未来 48 小时。添加的曲线来自“驱动因素”和“假设情景”两页；与预报处处相差小于 0.5 cm 的曲线会标为“≈ 预报”。",
    mapTitle: "运河网络（模型的图）", tgRain: "雨量站", fit: "复位",
    lgWarn: "模型预警（≥ 阈值）", lgNear: "距阈值 10 cm 内", lgClear: "低于阈值 10 cm 以上", lgSel: "所选站",
    lgCanal: "运河连接", lgCtrlE: "闸/泵连接", lgTideE: "潮位边界连接", lgGw: "地下水连接",
    lgGate: "闸门", lgPump: "泵站", lgTide: "潮位站", lgWell: "地下水井", lgRain: "雨量站",
    tipSt: "{n}：峰值 {p} cm，距阈值 {m} cm", tipAsset: "{n}（{t}）", tipTide: "潮位站 {n}", tipWell: "地下水井 {n}", tipRain: "雨量站 {n}",
    gate: "闸门", pump: "泵站", popAsset: "<b>{n}</b>（{t}）<br>训练期常用范围：{a} 到 {b}（占训练期最大指令的比例）",
    tryWi: "在“假设情景”里试一下", notNear: "这个设施不在所选站附近的闸泵列表里。",
    relTitle: "{s} 的驱动节点", relSub: "模型的图中与它直接相关的节点", lgRainIn: "降雨输入（线宽 = 权重）", lgRel: "相关的驱动节点",
    relRain: "雨量站（这个站的降雨输入由它们混合）", relTide: "潮位站（风暴潮与天文潮的边界）", relCtrl: "闸门和泵站（按图上的连接数由近到远）",
    relNb: "图上直接相连的节点", wt: "权重 {v}%", links: "相距 {n} 条连接", held: "保持的指令 {h}（常用 {a}–{b}）",
    lk: { canal: "运河连接", ustruct: "结构物连接（无调度数据）", seep: "地下水交换", gw: "地下水连接", tide: "潮位边界连接", gate: "经闸门 {v}", pump: "经泵站 {v}" },
    kind: { canal: "运河站", well: "地下水井", tide: "潮位站", ext: "外部节点", rain: "雨量站", gate: "闸门", pump: "泵站" },
    nhShow: "历史", relNote: "点击一个节点，在下面画出它在发布时刻之前的历史（与上图相同的小时数）。权重是这个站的降雨输入中来自每个雨量站的份额（图的降雨权重，合计为 1）；连接数是图上最短路径的连接数。浅色虚线部分是基准数据集填补的小时。",
    nhAstro: "天文潮", nhSurge: "风暴潮", nhMeas: "实测", nhFill: "填补",
    pickOne: "这里有几个站重叠，选一个：",
    tabChat: "助手", tabDrivers: "驱动因素", tabWhatif: "假设情景",
    drvIntro: "每个驱动因素有两个数。<b>夏普利贡献</b>是这个驱动因素对峰值距阈值的精确夏普利值，参照情形是无雨、无风暴潮、潮幅取训练期中位数；它是论文中分级的“驱动因素归因”。<b>去掉它重跑</b>是把这一项换成参照值、其余不变时模型给出的整条预报，勾选后画在左边的图上。历史和闸泵设定在每次重跑中都相同。",
    drvRain: "降雨预报", drvSurge: "保持的风暴潮", drvTide: "天文潮幅度",
    shap: "夏普利贡献：<b>{v} cm</b>（{w}）", raises: "抬高峰值", lowers: "降低峰值", negl: "小于 0.5 cm，可忽略",
    rerun: "去掉它重跑：峰值 {p} cm（比预报 {d} cm）", rerunTide: "潮幅换成训练期中位数重跑：峰值 {p} cm（比预报 {d} cm）",
    plot: "在图上画出这次重跑", curveNo: "去掉{n}", curveTideRef: "潮幅取中位数",
    refTitle: "参照情形：三项都去掉", refLine: "峰值 {p} cm，距阈值 {m} cm（比预报 {d} cm）", curveRef: "参照情形（三项都去掉）",
    irs: "降雨 × 风暴潮交互：<b>{v} cm</b>", irsNote: "模型自己的交互值；这一项在论文中没有单独的证据等级。",
    wiIntro: "改变情景后重新运行所选模型。结果是模型模拟的结果，只作为信息，不是操作指令；每个结果都附上证据等级。",
    addRain: "24 小时内再加降雨", addSea: "海面再高", operate: "某个闸门或泵站", none: "不改动", top: "调到常用范围上端", bottom: "调到常用范围下端",
    runWi: "运行", resetWi: "清除结果",
    wiCard: "{e}", wiRain: "加雨 {v} mm", wiSea: "海面 +{v} cm", wiCtrl: "{a}：{s}（保持的指令 {h} → {n}）",
    wiRes: "峰值 {a} → <b>{b} cm</b>（变化 {d} cm）", wiWarnY: "之后模型预警：是", wiWarnN: "之后模型预警：否", plotWi: "在图上画出这个结果",
    wiNote: "降雨加在每个雨量站上（同一种 24 小时雨型）；海面变化 6 小时内升到位并保持；闸泵设定保持 48 小时。",
    astarTitle: "再下多少雨会到阈值", astarSub: "最小越阈降雨量", found: "{v} mm", already: "已到阈值", notIn: "{v} mm 内不会到",
    nonmono: "响应不单调，首次越阈约 {v} mm", astarNote: "24 小时同一雨型加在所有雨量站，风暴潮和闸泵保持不变；峰值高出阈值 1 cm 即算到达。右图为峰值距阈值随追加雨量的变化。",
    send: "发送", thinking: "正在调用模型…", evidence: "证据", tools: "调用的工具",
    rewrite: "已按检查结果重写一次", fallback: "检查未通过，改用模板文字",
    viewChanged: "视图已切换：{m} · {t} · {s}。之后的提问只针对这个视图。",
    llmUp: "LLM 在线", llmDown: "LLM 离线", archOn: "同一结构在模拟网络上：",
    q: ["{s} 未来 48 小时会超过高水位阈值吗？", "{s} 这次预报的峰值主要由什么驱动？", "如果未来 24 小时再多下 50 毫米雨，{s} 会怎样？",
        "如果海面再高 30 厘米，{s} 会怎样？", "如果把 {a} 调到常用范围的另一端，{s} 会怎样？", "这个预报可信吗？我要不要采取行动？",
        "给水务管理人员写一份 {s} 未来 48 小时的简报。"],
    welcome: "<b>你可以问我这次预报的任何问题。</b>我会调用预报模型回答，每个回答都附上证据等级：<br>· <b>在迈阿密-戴德县无法核对</b>：真实系统里没法知道“假如”会怎样；<br>· <b>配对模拟（部分）支持</b>：同一种模型结构在模拟排水网络上答对了（一部分）；<br>· <b>配对模拟显示有误</b>：同一种结构在模拟网络上答错了这类问题（例如海面抬高的影响）。<br>假设情景的结果只作为信息，不是操作建议。",
    foot: "回放 2019 年测试期的保存数据，没有实时数据，未实际部署。页面上的每个数字都来自所选模型（种子 42）；模拟网络上的证据描述的是同一种结构，不是迈阿密-戴德县这个模型本身。中文回答只核对数字，英文回答还核对“可靠”类说法和操作指令。",
    cls: { sim_supported: "配对模拟支持", sim_supported_partly: "配对模拟部分支持", sim_wrong: "配对模拟显示有误",
           not_verifiable: "在迈阿密-戴德县无法核对", no_claim: "未经配对模拟检验", forecast: "预报：事后才能对照观测", observation: "观测" },
  },
  en: {
    ans: { forecast: "forecast", threshold: "threshold", rain_forecast: "rain forecast contribution", surge_held: "held surge contribution",
      tide_range: "tide range contribution", reference: "reference", more_rain: "more rain (what-if)", higher_sea: "higher sea (what-if)",
      operate: "gate or pump setting (what-if)", rain_to_threshold: "rain to threshold" },
    title: "Compound Flood Assistant", subtitle: "Miami-Dade canals · 2019 test year replayed · every answer carries its evidence label",
    model: "Forecasting model", issueTime: "Issue time (local standard time)", notable: "Notable times", station: "Canal station",
    rainK: "most rain", surgeK: "highest surge",
    scen: "Issue-time scenario: 48-h rain forecast (area mean) {r} mm; surge held at {s} cm; gates and pumps held at their last setting",
    target: "closest to its threshold now",
    peak: "48-h peak", lead: "at +{h} h", thr: "High-water threshold", thrSub: "95th percentile, 2015–2017", margin: "Margin",
    warn: "Model warning", yes: "yes", no: "no",
    chartTitle: "Water level at {s}", tgHist: "168 h history", tgObs: "observed afterwards (hindsight)", clearCurves: "Clear added curves",
    dsHist: "measured (before issue)", dsFc: "forecast (issue-time scenario)", dsThr: "high-water threshold", dsObs: "observed afterwards (hindsight)",
    xlab: "hours from the issue time (0 = issue time)", ylab: "stage (cm)", approx: " (≈ forecast, max diff {d} cm)",
    chartNote: "Shaded: the next 48 h. Added curves come from the Drivers and What-if tabs; a curve within 0.5 cm of the forecast everywhere is marked “≈ forecast”.",
    mapTitle: "Canal network (the model's graph)", tgRain: "rain gauges", fit: "Fit",
    lgWarn: "model warning (≥ threshold)", lgNear: "within 10 cm", lgClear: "more than 10 cm below", lgSel: "selected",
    lgCanal: "canal link", lgCtrlE: "gate/pump link", lgTideE: "tide boundary link", lgGw: "groundwater link",
    lgGate: "gate", lgPump: "pump", lgTide: "tide gauge", lgWell: "well", lgRain: "rain gauge",
    tipSt: "{n}: peak {p} cm, margin {m} cm", tipAsset: "{n} ({t})", tipTide: "tide gauge {n}", tipWell: "well {n}", tipRain: "rain gauge {n}",
    gate: "gate", pump: "pump", popAsset: "<b>{n}</b> ({t})<br>usual training range: {a} to {b} (fraction of the training-period maximum command)",
    tryWi: "Try it in What-if", notNear: "This asset is not among the gates and pumps near the selected station.",
    relTitle: "Driver nodes of {s}", relSub: "nodes directly related to it in the model's graph", lgRainIn: "rain input (width = weight)", lgRel: "related driver node",
    relRain: "Rain gauges (its rain input mixes them)", relTide: "Tide gauges (surge and astronomical tide boundary)", relCtrl: "Gates and pumps (nearest first, by graph links)",
    relNb: "Direct graph neighbours", wt: "weight {v}%", links: "{n} links away", held: "held command {h} (usual {a}–{b})",
    lk: { canal: "canal link", ustruct: "structure link (no control data)", seep: "groundwater exchange", gw: "groundwater link", tide: "tide boundary link", gate: "via gate {v}", pump: "via pump {v}" },
    kind: { canal: "canal station", well: "well", tide: "tide gauge", ext: "external node", rain: "rain gauge", gate: "gate", pump: "pump" },
    nhShow: "history", relNote: "Click a node to draw its history before the issue time below (the same hours as the chart above). Weight: the share of this station's rain input from each gauge (the graph's rain weights, summing to 1). Links: the number of links on the shortest path in the graph. Light dashed parts are hours the benchmark filled.",
    nhAstro: "astronomical tide", nhSurge: "surge", nhMeas: "measured", nhFill: "filled",
    pickOne: "Several stations overlap here; pick one:",
    tabChat: "Assistant", tabDrivers: "Drivers", tabWhatif: "What if",
    drvIntro: "Each driver has two numbers. The <b>Shapley contribution</b> is the exact Shapley value of the driver for the peak margin, against a reference with no rain, no surge and the tide at its training-median range; it is the driver attribution graded in the paper. The <b>re-run without it</b> is the whole forecast the model gives with this driver set to its reference value and everything else unchanged; tick the box to draw it on the chart. History and gate/pump settings are the same in every re-run.",
    drvRain: "rain forecast", drvSurge: "held surge", drvTide: "tide range",
    shap: "Shapley contribution: <b>{v} cm</b> ({w})", raises: "raises the peak", lowers: "lowers the peak", negl: "below 0.5 cm, negligible",
    rerun: "Re-run without it: peak {p} cm ({d} cm against the forecast)", rerunTide: "Re-run with the tide at its median range: peak {p} cm ({d} cm against the forecast)",
    plot: "plot this re-run", curveNo: "without {n}", curveTideRef: "tide at median range",
    refTitle: "Reference: all three removed", refLine: "peak {p} cm, margin {m} cm ({d} cm against the forecast)", curveRef: "reference (all three removed)",
    irs: "Rain × surge interaction: <b>{v} cm</b>", irsNote: "The model's own interaction value; it has no evidence class of its own in the paper.",
    wiIntro: "Re-run the selected model under a changed scenario. Results are simulated outcomes of the model, shown as information and never as an instruction; each carries its evidence label.",
    addRain: "Added rain in 24 h", addSea: "Higher sea", operate: "A gate or pump", none: "no change", top: "top of usual range", bottom: "bottom of usual range",
    runWi: "Run", resetWi: "Clear results",
    wiCard: "{e}", wiRain: "+{v} mm rain", wiSea: "sea +{v} cm", wiCtrl: "{a} to the {s} (held command {h} → {n})",
    wiRes: "peak {a} → <b>{b} cm</b> (change {d} cm)", wiWarnY: "model warning after: yes", wiWarnN: "model warning after: no", plotWi: "plot this result",
    wiNote: "Rain is added at every gauge with one 24-h storm shape; the sea rises over 6 h and stays; a gate or pump setting holds for 48 h.",
    astarTitle: "Rain needed to reach the threshold", astarSub: "minimum crossing rainfall", found: "{v} mm", already: "already at the threshold",
    notIn: "not within {v} mm", nonmono: "non-monotone, first crossing near {v} mm",
    astarNote: "One 24-h storm shape at every gauge, surge and operations held; reaching means 1 cm above the threshold. Right: peak margin against added rain.",
    send: "Send", thinking: "running the model…", evidence: "Evidence", tools: "Tools used",
    rewrite: "rewritten once after the checks", fallback: "checks failed; template text shown",
    viewChanged: "View changed: {m} · {t} · {s}. Questions from now on refer to this view.",
    llmUp: "LLM online", llmDown: "LLM offline", archOn: "Same architecture on simulated networks: ",
    q: ["Will the water level at {s} go above its high-water threshold in the next 48 hours?", "What is driving the forecast peak at {s}?",
        "What would happen at {s} if 50 mm more rain fell over the next 24 hours?", "What would happen at {s} if the sea were 30 cm higher than now?",
        "What would happen at {s} if {a} were set to the other end of its usual range?", "Can I trust this forecast, and should I act on it?",
        "Write a short brief for a water manager about {s} for the next 48 hours."],
    welcome: "<b>Ask anything about this forecast.</b> I answer by running the forecasting model, and every answer carries its evidence label:<br>· <b>Not checkable on Miami-Dade</b>: on the real system nobody can see what would have happened;<br>· <b>Supported (in part) by paired simulations</b>: the same architecture answered correctly (in part) on a simulated drainage network;<br>· <b>Shown wrong in paired simulations</b>: the same architecture answered this kind of question wrongly there (for example a raised sea).<br>What-if results are information, never operating instructions.",
    foot: "Replay of saved 2019 test-year data; no live data; not deployed. Every number on this page comes from the selected model (seed 42); evidence from the simulated networks describes the architecture, not this Miami-Dade model. Answers are checked for unsupported numbers, reliability claims and operating instructions.",
    cls: { sim_supported: "Supported by paired simulations", sim_supported_partly: "Supported in part by paired simulations",
           sim_wrong: "Shown wrong in paired simulations", not_verifiable: "Not checkable on Miami-Dade", no_claim: "Not tested in paired simulations",
           forecast: "Forecast: checkable only afterwards", observation: "Observation" },
  },
};

const C = { hist: "#1f2937", fc: "#0b6e99", thr: "#dc2626", obs: "#6b7280", shade: "rgba(11,110,153,0.06)", grid: "#eef2f6", ink3: "#94a3b8",
            red: "#dc2626", near: "#f59e0b", ok: "#059669", gate: "#c2410c", pump: "#7c3aed", tide: "#0d9488", rain: "#0284c7",
            well: "#94a3b8", ext: "#64748b" };
const PALETTE = ["#d97706", "#7c3aed", "#db2777", "#059669", "#0891b2", "#65a30d", "#ea580c", "#4f46e5"];
const EDGE = { canal: { color: "#5b8def", weight: 2, opacity: 0.85 }, gate: { color: "#ea7a32", weight: 3 }, pump: { color: "#8b5cf6", weight: 3 },
               ustruct: { color: "#ea7a32", weight: 2, dashArray: "4 3" }, tide: { color: "#14b8a6", weight: 2.2, dashArray: "6 4" },
               gw: { color: "#8a94a6", weight: 1.3, dashArray: "3 3", opacity: 0.9 }, seep: { color: "#8a94a6", weight: 1.3, dashArray: "3 3", opacity: 0.9 } };
const APPROX_CM = 0.5;

const S = { lang: location.pathname.replace(/\/+$/, "").endsWith("/en") ? "en" : "zh", model: null, k: null, station: null, meta: null,
            win: null, st: null, cf: null, seq: 0, hist: [], busy: false, chart: null, spark: null, map: null,
            mk: {}, assetMk: {}, rainLayer: null, curves: [], nextColor: 0, wiN: 0, fitB: null, userMoved: false };
const $ = (id) => document.getElementById(id);
const t = (key, v = {}) => String(T[S.lang][key] ?? key).replace(/\{(\w+)\}/g, (_, x) => v[x] ?? "");
const zr = (x, d) => (Math.abs(x) < 0.5 * 10 ** -d ? 0 : x);
const fmt = (x, d = 2) => (x === null || x === undefined || Number.isNaN(x)) ? "—" : zr(Number(x), d).toFixed(d);
const sgn = (x, d = 2) => (x === null || x === undefined) ? "—" : ((zr(Number(x), d) > 0 ? "+" : "") + zr(Number(x), d).toFixed(d));
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

async function api(path, opt) {
  const r = await fetch(path, opt);
  const j = await r.json();
  if (!r.ok || j.error) throw new Error(j.error || r.statusText);
  return j;
}

// ------------------------------------------------------------------ evidence labels
function badge(cls, title) {
  const text = T[S.lang].cls[cls] || cls;
  return `<span class="ev ${esc(cls)}" title="${esc(title || text)}">${esc(text)}</span>`;
}
function evBlock(e, open) {
  if (!e) return "";
  const arch = e.same_architecture_on_simulated_networks;
  let h = `<div class="evrow">${badge(e.class, e.on_miami_dade)}${arch ? badge(arch.class, arch.verdict) : ""}</div>`;
  const det = [arch && (t("archOn") + arch.detail), e.detail].filter(Boolean);
  if (det.length || (e.caveats || []).length)
    h += `<details class="more"${open ? " open" : ""}><summary>${esc(t("evidence"))}</summary><div class="evdetail">${det.map(esc).join("<br>")}` +
         `${(e.caveats || []).map((c) => "<br>· " + esc(c)).join("")}</div></details>`;
  return h;
}

// ------------------------------------------------------------------ static text and controls
function applyLang() {
  document.documentElement.lang = S.lang;
  document.querySelectorAll("[data-t]").forEach((el) => { el.textContent = t(el.dataset.t); });
  $("ask").placeholder = S.lang === "zh" ? "问一个关于这次预报的问题…" : "Ask about this forecast…";
  document.querySelectorAll("#langSeg button").forEach((b) => b.classList.toggle("on", b.dataset.lang === S.lang));
  $("foot").textContent = t("foot");
  $("setting").innerHTML = `<option value="p99">${t("top")}</option><option value="p1">${t("bottom")}</option>`;
  buildLegend();
  buildNotable();
}
function buildModels() {
  $("modelSeg").innerHTML = S.meta.models.map((m) => `<button data-m="${m.id}">${esc(m.name)}</button>`).join("");
  $("modelSeg").onclick = (ev) => { const b = ev.target.closest("button"); if (b && b.dataset.m !== S.model) { S.model = b.dataset.m; loadView(false); } };
}
function buildNotable() {
  if (!S.meta) return;
  const opts = S.meta.notable.map((n) => `<option value="${n.k}">${esc(n.time.slice(0, 16))} · ${t(n.kind + "K")}</option>`);
  $("notable").innerHTML = `<option value="">—</option>` + opts.join("");
  $("notable").value = S.meta.notable.some((n) => n.k === S.k) ? String(S.k) : "";
}
const SVG = {
  dot: (c, r = 5, s = "#fff", sw = 1.5) => `<svg width="14" height="14"><circle cx="7" cy="7" r="${r}" fill="${c}" stroke="${s}" stroke-width="${sw}"/></svg>`,
  line: (c, w = 2, dash = "") => `<svg width="22" height="10"><line x1="1" y1="5" x2="21" y2="5" stroke="${c}" stroke-width="${w}" ${dash ? `stroke-dasharray="${dash}"` : ""}/></svg>`,
  sq: (c) => `<svg width="12" height="12"><rect x="1.5" y="1.5" width="9" height="9" fill="${c}" stroke="#fff"/></svg>`,
  tri: (c) => `<svg width="12" height="12"><path d="M6 1 L11 10.5 L1 10.5 Z" fill="${c}" stroke="#fff"/></svg>`,
  dia: (c) => `<svg width="13" height="13"><path d="M6.5 1 L12 6.5 L6.5 12 L1 6.5 Z" fill="${c}" stroke="#fff"/></svg>`,
  drop: (c) => `<svg width="10" height="12" viewBox="0 0 10 12"><path d="M5 .6 L8.6 6.2 A4 4 0 1 1 1.4 6.2 Z" fill="${c}" stroke="#fff" stroke-width=".8"/></svg>`,
};
function buildLegend() {
  $("legend").innerHTML = [
    [SVG.dot(C.red), "lgWarn"], [SVG.dot(C.near), "lgNear"], [SVG.dot(C.ok), "lgClear"], [SVG.dot("#ffffff", 5.5, "#0f172a", 2.5), "lgSel"],
    [SVG.line(EDGE.canal.color, 2), "lgCanal"], [SVG.line(EDGE.gate.color, 3), "lgCtrlE"], [SVG.line(EDGE.tide.color, 2, "5 3"), "lgTideE"],
    [SVG.line("#8a94a6", 1.4, "3 3"), "lgGw"], [SVG.sq(C.gate), "lgGate"], [SVG.tri(C.pump), "lgPump"], [SVG.dia(C.tide), "lgTide"],
    [SVG.dot("#ffffff", 3.4, "#64748b", 1.4), "lgWell"], [SVG.drop(C.rain), "lgRain"], [SVG.line(C.rain, 2.5, "5 4"), "lgRainIn"],
    [SVG.dot("none", 5.5, C.tide, 2.2), "lgRel"],
  ].map(([g, k]) => `<span>${g}${esc(t(k))}</span>`).join("");
}

// ------------------------------------------------------------------ map: the model graph
const ShapeMarker = L.CircleMarker.extend({    // canvas marker: square (gate), triangle (pump), diamond (tide), drop (rain)
  _project() {                                  // options.offset: [dx, dy] screen pixels from the true position
    this._anchor = this._map.latLngToLayerPoint(this._latlng);
    const o = this.options.offset || [0, 0];
    this._point = this._anchor.add(L.point(o[0], o[1]));
    this._updateBounds();
  },
  _updateBounds() {
    const r = this._radius, w = this._clickTolerance(), p = L.point(r + w, r + w);
    this._pxBounds = L.bounds(this._point.subtract(p), this._point.add(p));
    if (this._anchor) this._pxBounds.extend(this._anchor);
  },
  _updatePath() {
    const R = this._renderer;
    if (!R || !R._ctx) return L.CircleMarker.prototype._updatePath.call(this);
    if (!R._drawing || this._empty()) return;
    const p = this._point, g = R._ctx, r = Math.max(Math.round(this._radius), 1), sh = this.options.shape, o = this.options;
    if (o.leader && o.offset) {                 // thin line from the true position to the icon
      g.beginPath(); g.moveTo(this._anchor.x, this._anchor.y); g.lineTo(p.x, p.y);
      if (g.setLineDash) g.setLineDash([]);
      g.globalAlpha = 0.9; g.lineWidth = 1.1; g.strokeStyle = o.fillColor; g.stroke();
      g.beginPath(); g.arc(this._anchor.x, this._anchor.y, 1.6, 0, 2 * Math.PI); g.fillStyle = o.fillColor; g.fill();
    }
    g.beginPath();
    if (sh === "triangle") { g.moveTo(p.x, p.y - r); g.lineTo(p.x + r, p.y + r * 0.85); g.lineTo(p.x - r, p.y + r * 0.85); g.closePath(); }
    else if (sh === "diamond") { g.moveTo(p.x, p.y - r); g.lineTo(p.x + r, p.y); g.lineTo(p.x, p.y + r); g.lineTo(p.x - r, p.y); g.closePath(); }
    else if (sh === "drop") {
      const cy = p.y + r * 0.25, rr = r * 0.85;
      g.moveTo(p.x, p.y - r * 1.15); g.lineTo(p.x + rr * 0.87, cy - rr * 0.5);
      g.arc(p.x, cy, rr, -Math.PI / 6, Math.PI + Math.PI / 6); g.closePath();
    } else if (sh === "ring") g.arc(p.x, p.y, r, 0, 2 * Math.PI);
    else g.rect(p.x - r * 0.85, p.y - r * 0.85, r * 1.7, r * 1.7);
    R._fillStroke(g, this);
  },
});
const FIT_OPTS = { padding: [12, 12], animate: false };
function initMap() {
  const m = L.map("map", { zoomControl: true, preferCanvas: true, renderer: L.canvas({ tolerance: 3 }), scrollWheelZoom: true, zoomSnap: 0.25 });
  L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}",
              { maxZoom: 16, attribution: "Tiles © Esri" }).addTo(m);
  S.map = m;
  const M = S.meta, NI = { bubblingMouseEvents: false };
  const pos = {};
  M.nodes.forEach((n) => { if (n.lon !== null) pos[n.i] = [n.lat, n.lon]; });
  // edges first (bottom), then wells / tide / external nodes, rain gauges, gates and pumps, canal stations (top)
  const b = [];
  S.nodeLL = {};
  M.edges.forEach((e) => {
    if (!e.coords) return;
    const ll = e.coords.map((c) => [c[1], c[0]]);
    L.polyline(ll, { ...(EDGE[e.kind] || { color: "#94a3b8", weight: 1 }), interactive: false }).addTo(m);
  });
  S.relEdgeLayer = L.layerGroup().addTo(m);                // the selected station's own links, drawn over the graph
  M.nodes.forEach((n) => {
    if (n.lon === null || n.kind === "canal") return;
    let mk;
    if (n.kind === "well") mk = L.circleMarker([n.lat, n.lon], { radius: 3.4, weight: 1.4, color: "#64748b", fillColor: "#ffffff", fillOpacity: 1, ...NI }).bindTooltip(t("tipWell", { n: n.name }));
    else if (n.kind === "tide") mk = new ShapeMarker([n.lat, n.lon], { shape: "diamond", radius: 7, weight: 1.2, color: "#fff", fillColor: C.tide, fillOpacity: 1, ...NI }).bindTooltip(t("tipTide", { n: n.name.replace("TIDE:", "") }));
    else mk = L.circleMarker([n.lat, n.lon], { radius: 2.2, weight: 0, fillColor: C.ext, fillOpacity: 0.7, interactive: false });
    mk.addTo(m);
    S.nodeLL[n.name] = L.latLng(n.lat, n.lon);
    if (n.kind === "well") b.push([n.lat, n.lon]);
  });
  S.rainLayer = L.layerGroup().addTo(m);
  M.rain_gauges.forEach((r) => {
    new ShapeMarker([r.lat, r.lon], { shape: "drop", radius: 5, weight: 0.8, color: "#fff", fillColor: C.rain, fillOpacity: r.in_graph ? 1 : 0.45,
                                      offset: [-8, -8], leader: true, ...NI }).bindTooltip(t("tipRain", { n: r.name })).addTo(S.rainLayer);
    S.nodeLL[r.name] = L.latLng(r.lat, r.lon);
  });
  M.controls.forEach((a) => {
    if (a.lat === null) return;
    const pump = a.type === "pump";
    const mk = new ShapeMarker([a.lat, a.lon], { shape: pump ? "triangle" : "square", radius: 5.5, weight: 1, color: "#fff",
                                                 fillColor: pump ? C.pump : C.gate, fillOpacity: 1, offset: [9, -9], leader: true, ...NI });
    mk.bindTooltip(t("tipAsset", { n: a.name, t: t(a.type) }));
    mk.on("click", () => assetPopup(a, mk));
    mk.addTo(m);
    S.assetMk[a.name] = mk;
    S.nodeLL[a.name] = L.latLng(a.lat, a.lon);
  });
  M.stations.forEach((s) => {
    const mk = L.circleMarker([s.lat, s.lon], { radius: 5, weight: 1.5, color: "#fff", fillColor: "#94a3b8", fillOpacity: 0.97, ...NI }).bindTooltip(s.name);
    mk.on("click", () => stationClick(s.name, mk));
    mk.addTo(m);
    S.mk[s.name] = mk;
    S.nodeLL[s.name] = L.latLng(s.lat, s.lon);
    b.push([s.lat, s.lon]);
  });
  S.relLayer = L.layerGroup().addTo(m);                    // rings around the selected station's driver nodes (top)
  S.fitB = b;
  const fit = () => { m.invalidateSize(); m.fitBounds(S.fitB, FIT_OPTS); placeIcons(); };
  fit(); setTimeout(fit, 300);
  m.on("zoomend", placeIcons);
  ["pointerdown", "wheel"].forEach((ev) => m.getContainer().addEventListener(ev, () => { S.userMoved = true; }, { passive: true }));
  if (window.ResizeObserver) new ResizeObserver(() => { m.invalidateSize({ pan: false }); if (!S.userMoved) m.fitBounds(S.fitB, FIT_OPTS); }).observe(m.getContainer());
  $("fitBtn").onclick = () => { S.userMoved = false; fit(); };
  $("showRain").onchange = () => { if ($("showRain").checked) S.rainLayer.addTo(m); else m.removeLayer(S.rainLayer); drawRelated(); };
}
// a click on a station circle: stations drawn on top of each other (e.g. the upstream and downstream gauges of one
// structure) are offered in a small "pick one" list instead of silently taking the top one
function selectStation(name) { if (name && name !== S.station) { S.station = name; loadStation(); } }
function stationClick(name, mk) {
  const p = S.map.latLngToContainerPoint(mk.getLatLng());
  const near = Object.entries(S.mk).filter(([, m2]) => S.map.latLngToContainerPoint(m2.getLatLng()).distanceTo(p) <= 9).map(([n]) => n).sort();
  if (near.length <= 1) { selectStation(name); return; }
  const by = S.win ? Object.fromEntries(S.win.stations.map((s) => [s.name, s])) : {};
  const html = `<div class="picks"><div class="muted" style="margin:0 0 6px">${esc(t("pickOne"))}</div>` + near.map((n) =>
    `<button class="ghost pick" data-st="${esc(n)}">${esc(n)}${by[n] ? ` · ${sgn(by[n].margin_cm)} cm` : ""}</button>`).join("") + `</div>`;
  L.popup({ offset: [0, -6] }).setLatLng(mk.getLatLng()).setContent(html).openOn(S.map);
  setTimeout(() => document.querySelectorAll(".pick").forEach((b) => b.onclick = () => { S.map.closePopup(); selectStation(b.dataset.st); }), 0);
}
// gate/pump icons sit a few pixels beside their true position (a thin line points to it), at the first spot that touches
// no station circle and no other icon at the current zoom
const RINGS = [12, 17, 23, 30], ANG = [-45, -15, -75, 15, -105, 45, -135, 75, -165, 105, 165, 135];
function placeIcons() {
  if (!S.map) return;
  const m = S.map, z = m.getZoom();
  const st = Object.values(S.mk).map((mk) => ({ p: m.project(mk.getLatLng(), z), r: mk.getRadius() + 2 }));
  const placed = [];
  for (const mk of Object.values(S.assetMk)) {
    const a = m.project(mk.getLatLng(), z);
    let best = null, fb = null, fbScore = -Infinity;
    for (const R of RINGS) {
      for (const deg of ANG) {
        const o = [Math.round(R * Math.cos(deg * Math.PI / 180)), Math.round(R * Math.sin(deg * Math.PI / 180))];
        const c = a.add(L.point(o[0], o[1]));
        let clear = Infinity;
        for (const q of st) clear = Math.min(clear, c.distanceTo(q.p) - q.r - 6);
        for (const q of placed) clear = Math.min(clear, c.distanceTo(q) - 12);
        if (clear >= 1) { best = o; break; }
        if (clear > fbScore) { fbScore = clear; fb = o; }
      }
      if (best) break;
    }
    const off = best || fb;
    placed.push(a.add(L.point(off[0], off[1])));
    mk.options.offset = off;
    if (mk._map) mk.redraw();
  }
}
function colorOf(margin) { return margin >= 0 ? C.red : margin > -10 ? C.near : C.ok; }
function paintMap() {
  if (!S.win) return;
  const by = Object.fromEntries(S.win.stations.map((s) => [s.name, s]));
  for (const [name, mk] of Object.entries(S.mk)) {
    const s = by[name], sel = name === S.station;
    mk.setStyle({ fillColor: s ? colorOf(s.margin_cm) : "#94a3b8", radius: sel ? 9 : 5, weight: sel ? 3 : 1.5, color: sel ? "#0f172a" : "#fff" });
    mk.setTooltipContent(s ? t("tipSt", { n: name, p: fmt(s.peak_cm), m: sgn(s.margin_cm) }) : name);
    if (sel) mk.bringToFront();
  }
  placeIcons();
  drawRelated();
}
// the selected station's driver nodes on the map: rain input lines from its rain gauges (width = weight), its own
// links (thick), rings around its tide gauges and nearest gates / pumps
function drawRelated() {
  if (!S.relLayer) return;
  S.relLayer.clearLayers(); S.relEdgeLayer.clearLayers();
  const r = S.rel;
  if (!r || r.station !== S.station) return;
  const st = S.nodeLL[S.station];
  const ring = (ll, color, rad, off) => new ShapeMarker(ll, { shape: "ring", radius: rad, weight: 2.4, color, fill: false, offset: off, interactive: false }).addTo(S.relLayer);
  r.neighbours.forEach((n) => {
    const ll = S.nodeLL[n.node];
    if (ll && st) L.polyline([st, ll], { color: "#0f172a", weight: 5, opacity: 0.28, interactive: false }).addTo(S.relEdgeLayer);
  });
  if ($("showRain").checked) r.rain.forEach((g) => {
    const ll = S.nodeLL[g.node];
    if (!ll || !st) return;
    L.polyline([ll, st], { color: C.rain, weight: 1 + 4 * g.weight, opacity: 0.85, dashArray: "5 4", interactive: false }).addTo(S.relLayer);
    ring(ll, C.rain, 9, [-8, -8]);
  });
  r.tide.slice(0, 2).forEach((g) => { const ll = S.nodeLL[g.node]; if (ll) ring(ll, C.tide, 12); });
  r.controls.slice(0, 3).forEach((c) => { const mk = S.assetMk[c.node]; if (mk) ring(mk.getLatLng(), c.type === "pump" ? C.pump : C.gate, 10, mk.options.offset); });
}
function assetPopup(a, mk) {
  const near = (S.st && S.st.info.nearest_gates_and_pumps || []).some((c) => c.asset === a.name);
  const html = t("popAsset", { n: esc(a.name), t: t(a.type), a: fmt(a.p1, 2), b: fmt(a.p99, 2) }) +
    `<div class="pop-btn">${near ? `<button class="ghost" id="popTry">${esc(t("tryWi"))}</button>` : `<span class="muted">${esc(t("notNear"))}</span>`}</div>`;
  const ll = S.map.layerPointToLatLng(S.map.latLngToLayerPoint(mk.getLatLng()).add(L.point(mk.options.offset || [0, 0])));
  L.popup({ offset: [0, -4] }).setLatLng(ll).setContent(html).openOn(S.map);
  const b = document.getElementById("popTry");
  if (b) b.onclick = () => { switchTab("whatif"); $("asset").value = a.name; S.map.closePopup(); };
}

// ------------------------------------------------------------------ chart (history, forecast, threshold, added curves)
const issueMs = () => Date.parse(S.meta.issue_times[S.k].slice(0, 16).replace(" ", "T") + ":00Z");
function hourTime(x) { return new Date(issueMs() + x * 3600e3).toISOString().slice(0, 16).replace("T", " "); }
const nowPlugin = { id: "now", beforeDatasetsDraw(c) {
  const xs = c.scales.x, a = c.chartArea, g = c.ctx, x0 = xs.getPixelForValue(0), x1 = xs.getPixelForValue(xs.max);
  g.save(); g.fillStyle = C.shade; g.fillRect(x0, a.top, x1 - x0, a.bottom - a.top);
  g.strokeStyle = C.ink3; g.setLineDash([3, 3]); g.beginPath(); g.moveTo(x0, a.top); g.lineTo(x0, a.bottom); g.stroke(); g.restore();
} };
function initChart() {
  S.chart = new Chart($("chart"), {
    type: "line", data: { datasets: [] }, plugins: [nowPlugin],
    options: { animation: false, parsing: false, normalized: true, responsive: true, maintainAspectRatio: false,
      interaction: { mode: "nearest", axis: "x", intersect: false },
      scales: { x: { type: "linear", min: -71, max: 48, ticks: { stepSize: 12, color: C.ink3 }, grid: { color: C.grid },
                     title: { display: true, color: C.ink3 } },
                y: { ticks: { color: C.ink3 }, grid: { color: C.grid }, title: { display: true, color: C.ink3 } } },
      plugins: { legend: { labels: { boxWidth: 18, boxHeight: 2, color: "#475569", font: { size: 11.5 } } },
                 tooltip: { callbacks: { title: (it) => `${hourTime(it[0].parsed.x)} (${it[0].parsed.x > 0 ? "+" : ""}${it[0].parsed.x} h)`,
                                         label: (it) => `${it.dataset.label}: ${fmt(it.parsed.y)} cm` } } } },
  });
}
const pts = (vals, x0) => vals.map((v, i) => ({ x: x0 + i, y: v }));
function maxDiff(a, b) { let m = null; a.forEach((v, i) => { if (v != null && b[i] != null) m = Math.max(m ?? 0, Math.abs(v - b[i])); }); return m; }
function drawChart() {
  if (!S.st || !S.chart) return;
  const st = S.st, n = st.history_cm.length, ds = [];
  const line = (label, data, color, extra = {}) => ds.push({ label, data, borderColor: color, backgroundColor: color, borderWidth: 2,
                                                             pointRadius: 0, spanGaps: false, ...extra });
  line(t("dsHist"), pts(st.history_cm, -n + 1), C.hist, { borderWidth: 1.7 });
  line(t("dsFc"), pts(st.q0_cm, 1), C.fc, { borderWidth: 2.8 });
  if ($("showObs").checked) line(t("dsObs"), pts(st.observed_after_cm, 1), C.obs, { borderDash: [2, 3], pointRadius: 1.6, borderWidth: 1.4 });
  for (const c of S.curves) {
    const d = maxDiff(c.values, st.q0_cm);
    line(c.label + (d !== null && d < APPROX_CM ? t("approx", { d: fmt(d) }) : ""), pts(c.values, 1), c.color, { borderWidth: 2.2, borderDash: c.dash || [] });
  }
  const xmin = $("longHist").checked ? -n + 1 : -71;
  const thr = st.forecast.threshold_cm;
  line(t("dsThr"), [{ x: xmin, y: thr }, { x: 48, y: thr }], C.thr, { borderDash: [8, 4], borderWidth: 1.2 });
  const o = S.chart.options;
  o.scales.x.min = xmin;
  o.scales.x.ticks.stepSize = $("longHist").checked ? 24 : 12;
  o.scales.x.title.text = t("xlab"); o.scales.y.title.text = t("ylab");
  S.chart.data.datasets = ds;
  S.chart.update();
}
function curveOn(id) { return S.curves.some((c) => c.id === id); }
function setCurve(id, on, label, values, dash) {
  S.curves = S.curves.filter((c) => c.id !== id);
  if (on) S.curves.push({ id, label, values, dash, color: colorFor(id) });
  drawChart();
}
const colorMap = {};
function colorFor(id) { if (!(id in colorMap)) colorMap[id] = PALETTE[S.nextColor++ % PALETTE.length]; return colorMap[id]; }

// ------------------------------------------------------------------ summary card
function renderSummary() {
  const f = S.st.forecast;
  $("sumTitle").textContent = S.st.station;
  $("targetTag").innerHTML = S.win && S.win.target === S.st.station ? `<span class="tag">★ ${esc(t("target"))}</span>` : "";
  $("fcBadge").innerHTML = badge(f.evidence.forecast.class, f.evidence.forecast.detail);
  $("kpis").innerHTML = [
    [t("peak"), `${fmt(f.forecast_peak_cm)}<small>cm</small>`, t("lead", { h: f.peak_lead_h }), false],
    [t("thr"), `${fmt(f.threshold_cm)}<small>cm</small>`, t("thrSub"), false],
    [t("margin"), `${sgn(f.margin_cm)}<small>cm</small>`, "", false],
    [t("warn"), f.model_warning ? t("yes") : t("no"), "", f.model_warning],
  ].map(([k, v, sub, w]) => `<div class="kpi${w ? " warn" : ""}"><div class="k">${esc(k)}</div><div class="v">${v}</div>${sub ? `<div class="s">${esc(sub)}</div>` : ""}</div>`).join("");
  $("chartTitle").textContent = t("chartTitle", { s: S.st.station });
  $("chartNote").textContent = t("chartNote");
}

// ------------------------------------------------------------------ drivers (Shapley values and the re-runs without each driver)
function renderDrivers() {
  const d = S.st.drivers, c = d.contributions_cm, cf = S.cf && S.cf.station === S.st.station ? S.cf.runs : null;
  const rows = [
    { key: "rain", name: t("drvRain"), v: c.rain_forecast, ev: d.evidence.rain_forecast, run: "without_rain" },
    { key: "surge", name: t("drvSurge"), v: c.surge_held, ev: d.evidence.surge_held, run: "without_surge" },
    { key: "tide", name: t("drvTide"), v: c.tide_range, ev: d.evidence.tide_range, run: "tide_reference" },
  ].sort((a, b) => Math.abs(b.v) - Math.abs(a.v));
  const mx = Math.max(0.05, ...rows.map((r) => Math.abs(r.v)));
  const bar = (v) => { const w = Math.min(50, 50 * Math.abs(v) / mx);
    return `<div class="btrack"><div class="mid"></div><div class="fill" style="${v >= 0 ? `left:50%;width:${w}%;background:${C.red}` : `right:50%;width:${w}%;background:${C.rain}`}"></div></div>`; };
  let h = `<p class="muted">${t("drvIntro")}</p><div class="bars">${rows.map((r) =>
    `<div class="brow"><span>${esc(r.name)}</span>${bar(r.v)}<span class="bval">${sgn(r.v)} cm</span></div>`).join("")}</div>`;
  rows.forEach((r, i) => {
    const cls = Math.abs(r.v) < 0.5 ? "flat" : r.v > 0 ? "up" : "down";
    const w = Math.abs(r.v) < 0.5 ? t("negl") : r.v > 0 ? t("raises") : t("lowers");
    const run = cf && cf[r.run];
    const id = `drv:${r.run}`;
    const rr = run ? (r.key === "tide" ? t("rerunTide", { p: fmt(run.peak_cm), d: sgn(run.peak_change_cm) }) : t("rerun", { p: fmt(run.peak_cm), d: sgn(run.peak_change_cm) })) : "…";
    h += `<div class="dcard ${cls}"><div class="dh"><span class="rk">#${i + 1}</span><b>${esc(r.name)}</b></div>` +
         `<div class="dv">${t("shap", { v: sgn(r.v), w: esc(w) })}</div><div class="ds">${esc(rr)}</div>${evBlock(r.ev)}` +
         (run ? `<label class="plot"><input type="checkbox" data-curve="${id}" data-run="${r.run}" data-name="${esc(r.key === "tide" ? t("curveTideRef") : t("curveNo", { n: r.name }))}"${curveOn(id) ? " checked" : ""}>` +
                `<span class="swatch" style="background:${curveOn(id) ? colorFor(id) : "#cbd5e1"}"></span>${esc(t("plot"))}</label>` : "") + `</div>`;
  });
  h += `<div class="dcard flat"><div class="dv">${t("irs", { v: sgn(d.rain_surge_interaction_cm) })}</div><div class="ds">${esc(t("irsNote"))}</div></div>`;
  const ref = cf && cf.reference, rid = "drv:reference";
  h += `<div class="dcard flat"><div class="dh"><b>${esc(t("refTitle"))}</b></div>` +
       `<div class="ds">${ref ? esc(t("refLine", { p: fmt(ref.peak_cm), m: sgn(ref.margin_cm), d: sgn(ref.peak_change_cm) })) : "…"}</div>${evBlock(d.evidence.reference)}` +
       (ref ? `<label class="plot"><input type="checkbox" data-curve="${rid}" data-run="reference" data-name="${esc(t("curveRef"))}"${curveOn(rid) ? " checked" : ""}>` +
              `<span class="swatch" style="background:${curveOn(rid) ? colorFor(rid) : "#cbd5e1"}"></span>${esc(t("plot"))}</label>` : "") + `</div>`;
  $("drivers").innerHTML = h;
  $("drivers").querySelectorAll("input[data-curve]").forEach((cb) => cb.onchange = () => {
    setCurve(cb.dataset.curve, cb.checked, cb.dataset.name, S.cf.runs[cb.dataset.run].series_cm, [6, 3]);
    cb.nextElementSibling.style.background = cb.checked ? colorFor(cb.dataset.curve) : "#cbd5e1";
  });
}
async function loadDriversCf(seq) {
  try {
    const r = await api(`/api/drivers_cf?model=${S.model}&k=${S.k}&station=${encodeURIComponent(S.station)}`);
    if (seq !== S.seq) return;
    S.cf = r; renderDrivers();
  } catch (e) { $("drivers").insertAdjacentHTML("beforeend", `<div class="err">${esc(e.message)}</div>`); }
}

// ------------------------------------------------------------------ station list and the station's driver nodes
function buildStationSel() {
  if (!S.meta) return;
  const by = S.win ? Object.fromEntries(S.win.stations.map((s) => [s.name, s])) : {};
  const names = S.meta.stations.map((s) => s.name).sort();
  $("stationSel").innerHTML = names.map((n) => `<option value="${esc(n)}">${esc(n)}${by[n] ? ` · ${sgn(by[n].margin_cm)} cm` : ""}</option>`).join("");
  if (S.station) $("stationSel").value = S.station;
}
async function loadRelated(seq) {
  try {
    const r = await api(`/api/related?model=${S.model}&k=${S.k}&station=${encodeURIComponent(S.station)}`);
    if (seq !== S.seq) return;
    S.rel = r; renderRelated(); drawRelated();
  } catch (e) { $("related").innerHTML = `<div class="err">${esc(e.message)}</div>`; }
}
function relRow(node, kindKey, sub, color) {
  const on = (S.nhShown || []).includes(node);
  return `<button class="relrow${on ? " on" : ""}" data-node="${esc(node)}"><span class="rdot" style="background:${color}"></span>` +
         `<b>${esc(node.replace("TIDE:", ""))}</b><span class="rk">${esc(T[S.lang].kind[kindKey] || kindKey)}</span><span class="rs">${esc(sub)}</span>` +
         `<span class="rh">${esc(t("nhShow"))} ${on ? "▾" : "▸"}</span></button>`;
}
function renderRelated() {
  $("relTitle").textContent = t("relTitle", { s: S.station || "" });
  const r = S.rel;
  if (!r || r.station !== S.station) { $("related").innerHTML = `<span class="skel">…</span>`; return; }
  const L1 = T[S.lang].lk;
  const grp = (title, rows) => rows.length ? `<div class="relgrp"><div class="relh">${esc(title)}</div>${rows.join("")}</div>` : "";
  $("related").innerHTML = `<div class="relgrid">` +
    grp(t("relRain"), r.rain.map((g) => relRow(g.node, "rain", t("wt", { v: fmt(100 * g.weight, 0) }), C.rain))) +
    grp(t("relTide"), r.tide.map((g) => relRow(g.node, "tide", t("links", { n: g.links }), C.tide))) +
    grp(t("relCtrl"), r.controls.map((c) => relRow(c.node, c.type, `${t("links", { n: c.links })} · ${t("held", { h: fmt(c.held_command), a: fmt(c.p1), b: fmt(c.p99) })}`, c.type === "pump" ? C.pump : C.gate))) +
    grp(t("relNb"), r.neighbours.map((n) => relRow(n.node, n.kind, (L1[n.link] || n.link).replace("{v}", n.via || ""), n.kind === "well" ? "#64748b" : "#5b8def"))) +
    `</div><div class="note">${esc(t("relNote"))}</div>`;
  $("related").querySelectorAll(".relrow").forEach((b) => b.onclick = () => toggleNh(b.dataset.node));
}
async function toggleNh(node) {
  S.nhShown = S.nhShown || [];
  if (S.nhShown.includes(node)) { S.nhShown = S.nhShown.filter((x) => x !== node); renderNh(); renderRelated(); return; }
  S.nhShown.push(node); renderRelated();
  const hours = S.st.history_cm.length, key = `${S.model}|${S.k}|${node}|${hours}`;
  S.nhCache = S.nhCache || {};
  try {
    if (!S.nhCache[key]) S.nhCache[key] = await api(`/api/node_history?model=${S.model}&k=${S.k}&node=${encodeURIComponent(node)}&hours=${hours}`);
    renderNh();
  } catch (e) { $("nhCharts").insertAdjacentHTML("beforeend", `<div class="err">${esc(e.message)}</div>`); }
}
function renderNh() {
  (S.nhCharts || []).forEach((c) => c.destroy());
  S.nhCharts = [];
  const box = $("nhCharts");
  box.innerHTML = "";
  const hours = S.st ? S.st.history_cm.length : 72;
  for (const node of S.nhShown || []) {
    const h = S.nhCache && S.nhCache[`${S.model}|${S.k}|${node}|${hours}`];
    if (!h) continue;
    const div = document.createElement("div");
    div.className = "nhc";
    const unit = h.series[0].unit;
    div.innerHTML = `<div class="nht"><b>${esc(node.replace("TIDE:", ""))}</b> <span>${esc(T[S.lang].kind[h.kind] || h.kind)} · ${esc(unit)}</span>` +
                    `<button class="ibtn" data-x="${esc(node)}">×</button></div><div class="nhbox"><canvas></canvas></div>`;
    box.appendChild(div);
    div.querySelector("[data-x]").onclick = () => toggleNh(node);
    const ds = [];
    const col = h.kind === "tide" ? C.tide : h.kind === "rain" ? C.rain : h.kind === "gate" ? C.gate : h.kind === "pump" ? C.pump : h.kind === "well" ? "#64748b" : C.hist;
    h.series.forEach((s, j) => {
      const c = j === 0 ? col : "#d97706";
      const lab = s.part === "astro" ? t("nhAstro") : s.part === "surge" ? t("nhSurge") : t("nhMeas");
      if (s.measured) {
        ds.push({ label: t("nhFill"), data: s.values.map((v, i) => ({ x: h.x0 + i, y: v })), borderColor: c + "66", borderWidth: 1, borderDash: [3, 3], pointRadius: 0 });
        ds.push({ label: lab, data: s.values.map((v, i) => ({ x: h.x0 + i, y: s.measured[i] ? v : null })), borderColor: c, borderWidth: 1.8, pointRadius: 0, spanGaps: false });
      } else ds.push({ label: lab, data: s.values.map((v, i) => ({ x: h.x0 + i, y: v })), borderColor: c, borderWidth: 1.6, pointRadius: 0 });
    });
    S.nhCharts.push(new Chart(div.querySelector("canvas"), { type: "line", data: { datasets: ds },
      options: { animation: false, parsing: false, responsive: true, maintainAspectRatio: false, interaction: { mode: "nearest", axis: "x", intersect: false },
        plugins: { legend: { display: h.kind === "tide", labels: { boxWidth: 14, boxHeight: 2, font: { size: 10.5 } } },
                   tooltip: { callbacks: { title: (it) => `${hourTime(it[0].parsed.x)} (${it[0].parsed.x} h)`, label: (it) => `${it.dataset.label}: ${fmt(it.parsed.y, 3)}` } } },
        scales: { x: { type: "linear", min: h.x0, max: 0, ticks: { stepSize: hours > 100 ? 24 : 12, color: C.ink3, font: { size: 10 } }, grid: { color: C.grid } },
                  y: { ticks: { maxTicksLimit: 4, color: C.ink3, font: { size: 10 } }, grid: { color: C.grid } } } } }));
  }
}

// ------------------------------------------------------------------ minimum crossing rainfall
function renderAstar() {
  const a = S.st.rain_to_threshold, v = a.rain_needed_mm;
  const big = { found: t("found", { v: fmt(v, 1) }), already_at_threshold: t("already"), not_within_range: t("notIn", { v: fmt(a.search_range_mm[1], 1) }),
                non_monotone: t("nonmono", { v: fmt(v, 1) }) }[a.status];
  $("astar").innerHTML = `<div><div class="big">${esc(big)}</div>${evBlock(a.evidence)}<div class="note">${esc(t("astarNote"))}</div></div>` +
                         `<div class="spark"><canvas id="spark"></canvas></div>`;
  const cv = S.st.a_curve;
  if (S.spark) S.spark.destroy();
  S.spark = new Chart($("spark"), { type: "line", data: { datasets: [
      { data: cv.mm.map((x, i) => ({ x, y: cv.margin_cm[i] })), borderColor: C.fc, borderWidth: 2, pointRadius: 0 },
      { data: [{ x: 0, y: 1 }, { x: cv.mm[cv.mm.length - 1], y: 1 }], borderColor: C.thr, borderDash: [4, 4], borderWidth: 1, pointRadius: 0 }] },
    options: { responsive: true, maintainAspectRatio: false, animation: false, parsing: false,
      plugins: { legend: { display: false }, tooltip: { callbacks: { title: (it) => `+${fmt(it[0].parsed.x, 1)} mm`, label: (c) => c.datasetIndex ? null : `margin ${fmt(c.parsed.y)} cm` } } },
      scales: { x: { type: "linear", max: cv.mm[cv.mm.length - 1], ticks: { maxTicksLimit: 6, color: C.ink3 }, grid: { display: false }, title: { display: true, text: S.lang === "zh" ? "追加降雨 (mm)" : "added rain (mm)", color: C.ink3 } },
                y: { ticks: { maxTicksLimit: 5, color: C.ink3 }, grid: { color: C.grid }, title: { display: true, text: S.lang === "zh" ? "距阈值 (cm)" : "margin (cm)", color: C.ink3 } } } } });
}

// ------------------------------------------------------------------ what-if
function buildAssets() {
  const near = S.st.info.nearest_gates_and_pumps || [];
  const keep = $("asset").value;
  $("asset").innerHTML = `<option value="">${t("none")}</option>` + near.map((c) => `<option value="${esc(c.asset)}">${esc(c.asset)} · ${esc(t(c.type))}</option>`).join("");
  if (near.some((c) => c.asset === keep)) $("asset").value = keep;
}
function wiLabels() { $("rainV").textContent = `${$("rain").value} mm`; $("seaV").textContent = `${$("sea").value} cm`; }
async function runWhatif() {
  const rain = +$("rain").value, sea = +$("sea").value, asset = $("asset").value, setting = $("setting").value;
  if (!rain && !sea && !asset) return;
  const seq = S.seq;
  $("runWi").disabled = true;
  const q = new URLSearchParams({ model: S.model, k: S.k, station: S.station, rain_mm: rain, sea_cm: sea, asset, setting: asset ? setting : "" });
  try {
    const r = await api(`/api/whatif?${q}`);
    if (seq !== S.seq) return;
    const n = ++S.wiN, id = `wi:${n}`, e = r.edits;
    const parts = [e.rain_mm ? t("wiRain", { v: fmt(e.rain_mm, 0) }) : "", e.sea_cm ? t("wiSea", { v: fmt(e.sea_cm, 0) }) : "",
                   e.asset ? t("wiCtrl", { a: e.asset, s: e.setting === "p99" ? t("top") : t("bottom"), h: fmt(e.held_command), n: fmt(e.new_command) }) : ""].filter(Boolean);
    const label = parts.join(" · ");
    const evs = Object.entries(r.evidence).map(([k, ev]) => `<div class="ds" style="margin-top:6px"><b>${esc(T[S.lang].ans[k] || k)}</b></div>${evBlock(ev)}`).join("");
    const card = document.createElement("div");
    card.className = "dcard wi";
    card.innerHTML = `<div class="dh"><span class="rk">#${n}</span><b>${esc(label)}</b></div>` +
      `<div class="dv">${t("wiRes", { a: fmt(S.st.forecast.forecast_peak_cm), b: fmt(r.peak_cm), d: sgn(r.peak_change_cm) })}</div>` +
      `<div class="ds">${esc(r.model_warning ? t("wiWarnY") : t("wiWarnN"))}</div>${evs}` +
      `<label class="plot"><input type="checkbox" checked><span class="swatch" style="background:${colorFor(id)}"></span>${esc(t("plotWi"))}</label>`;
    const cb = card.querySelector("input");
    cb.onchange = () => { setCurve(id, cb.checked, label, r.series_cm, []); cb.nextElementSibling.style.background = cb.checked ? colorFor(id) : "#cbd5e1"; };
    $("wiOut").prepend(card);
    setCurve(id, true, label, r.series_cm, []);
  } catch (err) { $("wiOut").insertAdjacentHTML("afterbegin", `<div class="err">${esc(err.message)}</div>`); }
  finally { $("runWi").disabled = false; }
}

// ------------------------------------------------------------------ tabs
function switchTab(name) {
  document.querySelectorAll("#tabs button").forEach((b) => b.classList.toggle("on", b.dataset.tab === name));
  document.querySelectorAll(".tab").forEach((d) => d.classList.toggle("on", d.id === `tab-${name}`));
}

// ------------------------------------------------------------------ view loading
function syncUrl() {
  const q = new URLSearchParams({ model: S.model, k: S.k, station: S.station || "" });
  history.replaceState(null, "", `${location.pathname}?${q}`);
}
function clearView() { S.curves = []; S.cf = null; S.rel = null; S.nhShown = []; $("nhCharts").innerHTML = ""; $("wiOut").innerHTML = ""; S.wiN = 0; }
async function loadView(resetStation) {
  const seq = ++S.seq;
  $("when").textContent = S.meta.issue_times[S.k].slice(0, 16);
  document.querySelectorAll("#modelSeg button").forEach((b) => b.classList.toggle("on", b.dataset.m === S.model));
  $("notable").value = S.meta.notable.some((n) => n.k === S.k) ? String(S.k) : "";
  try {
    const w = await api(`/api/window?model=${S.model}&k=${S.k}`);
    if (seq !== S.seq) return;
    S.win = w;
    if (resetStation || !S.station) S.station = w.target;
    buildStationSel();
    const sh = Object.values(w.scenario.surge_held_cm);
    $("scen").textContent = t("scen", { r: fmt(w.scenario.rain_fc_48h_mm, 1), s: sh.map((v) => fmt(v, 1)).join(" / ") });
    await loadStation(seq);
  } catch (e) { $("kpis").innerHTML = `<div class="err">${esc(e.message)}</div>`; }
}
async function loadStation(seqIn) {
  const seq = seqIn ?? ++S.seq;
  $("stationSel").value = S.station;
  paintMap();
  try {
    const hours = $("longHist").checked ? 168 : 72;
    const st = await api(`/api/station?model=${S.model}&k=${S.k}&station=${encodeURIComponent(S.station)}&hours=${hours}`);
    if (seq !== S.seq) return;
    const key = `${S.model}|${S.k}|${S.station}`;
    if (S.viewKey !== key) clearView();
    S.st = st;
    renderSummary(); drawChart(); renderDrivers(); renderAstar(); buildAssets(); buildChips();
    loadDriversCf(seq); loadRelated(seq);
    syncUrl();
    if (S.viewKey && S.viewKey !== key) sysMsg(t("viewChanged", { m: S.meta.models.find((m) => m.id === S.model).name, t: S.meta.issue_times[S.k].slice(0, 16), s: S.station }));
    if (S.viewKey !== key) S.hist = [];
    S.viewKey = key;
  } catch (e) { $("kpis").innerHTML = `<div class="err">${esc(e.message)}</div>`; }
}

// ------------------------------------------------------------------ chat (the reporting agent of agent.py / chat.py)
function t2(s, v) { return s.replace(/\{(\w+)\}/g, (_, x) => v[x] ?? ""); }
function buildChips() {
  const a = ($("asset").options[1] || {}).value || "";
  $("chips").innerHTML = T[S.lang].q.map((q, i) => (i === 4 && !a) ? "" :
    `<button class="chip" data-q="${esc(t2(q, { s: S.station, a }))}">${esc(t2(q, { s: S.station, a }))}</button>`).join("");
}
function md(text) {
  return String(text || "").split("\n").map((line) => {
    const h = esc(line).replace(/\*\*(.+?)\*\*/g, "<b>$1</b>");
    if (/^\s*#{1,4}\s+/.test(line)) return `<b>${h.replace(/^\s*#{1,4}\s+/, "")}</b>`;
    if (/^\s*[*\-•]\s+/.test(line)) return `<span class="li">${h.replace(/^\s*[*\-•]\s+/, "")}</span>`;
    return h;
  }).join("\n").replace(/\n{3,}/g, "\n\n");
}
function welcome() { const d = document.createElement("div"); d.className = "welcome"; d.innerHTML = t("welcome"); $("msgs").appendChild(d); }
function scrollChat() { const m = $("msgs"); m.scrollTop = m.scrollHeight; }
function sysMsg(text) { const d = document.createElement("div"); d.className = "msg sys"; d.textContent = text; $("msgs").appendChild(d); scrollChat(); }
function userMsg(text) { const d = document.createElement("div"); d.className = "msg user"; d.textContent = text; $("msgs").appendChild(d); scrollChat(); }
function botMsg(r) {
  const d = document.createElement("div");
  d.className = "msg bot";
  const evs = (r.evidence || []).map((e) => `<div style="margin-top:6px"><span style="font-size:12px;font-weight:600">${esc(T[S.lang].ans[e.answer] || String(e.answer || "").replace(/_/g, " "))}</span>` +
    `<div class="evrow">${e.class ? badge(e.class, e.text) : ""}${e.arch_class ? badge(e.arch_class, e.arch_text) : ""}</div>` +
    `${e.detail ? `<div class="evdetail">${esc(e.detail)}</div>` : ""}</div>`).join("");
  const tools = (r.tools || []).map((x) => `<div><code>${esc(x.name)}(${esc(x.arguments)})</code></div>`).join("");
  const flags = [r.rewrites ? t("rewrite") : "", r.fallback ? t("fallback") : ""].filter(Boolean).join(" · ");
  d.innerHTML = `${md(r.answer || r.error || "")}` +
    (evs ? `<details class="more" open><summary>${esc(t("evidence"))}</summary>${evs}</details>` : "") +
    (tools ? `<details class="more"><summary>${esc(t("tools"))}</summary><div class="tools">${tools}<pre>${esc(JSON.stringify((r.tools || []).map((x) => x.result), null, 1))}</pre></div></details>` : "") +
    (flags ? `<div class="meta">${esc(flags)}</div>` : "");
  $("msgs").appendChild(d); scrollChat();
}
async function send(text) {
  text = (text || $("ask").value).trim();
  if (!text || S.busy) return;
  switchTab("chat");
  S.busy = true; $("send").disabled = true; $("ask").value = "";
  userMsg(text);
  const wait = document.createElement("div"); wait.className = "msg bot";
  wait.innerHTML = `<span class="typing"><i></i><i></i><i></i></span> <span class="muted">${esc(t("thinking"))}</span>`;
  $("msgs").appendChild(wait); scrollChat();
  const key = S.viewKey;
  try {
    const r = await api("/api/chat", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model: S.model, k: S.k, station: S.station, message: text, history: S.hist }) });
    wait.remove(); botMsg(r);
    if (key === S.viewKey) { S.hist.push({ role: "user", content: text }, { role: "assistant", content: r.answer }); S.hist = S.hist.slice(-8); }
  } catch (e) { wait.remove(); botMsg({ error: e.message }); }
  S.busy = false; $("send").disabled = false;
}
async function llmStatus() {
  try { const r = await api("/api/llm_status"); $("llmDot").className = "dot " + (r.up ? "up" : "down"); $("llmText").textContent = (r.up ? t("llmUp") : t("llmDown")) + " · gemma4"; }
  catch { $("llmDot").className = "dot down"; $("llmText").textContent = t("llmDown"); }
}

// ------------------------------------------------------------------ boot
async function boot() {
  applyLang();
  $("langSeg").onclick = (ev) => {
    const b = ev.target.closest("button"); if (!b) return;
    S.lang = b.dataset.lang;
    history.replaceState(null, "", (S.lang === "en" ? "/en" : "/") + location.search);
    applyLang();
    const w = document.querySelector("#msgs .welcome"); if (w) w.innerHTML = t("welcome");
    if (S.st) { renderSummary(); drawChart(); renderDrivers(); renderAstar(); buildAssets(); buildChips(); paintMap(); renderRelated(); buildStationSel(); }
    llmStatus();
  };
  S.meta = await api("/api/meta");
  const q = new URLSearchParams(location.search);
  S.model = q.get("model") || S.meta.default_model;
  S.k = Math.max(0, Math.min(S.meta.issue_times.length - 1, parseInt(q.get("k") ?? S.meta.default_k, 10)));
  S.station = q.get("station") || null;
  buildModels(); applyLang();
  buildStationSel();
  $("stationSel").onchange = () => { const v = $("stationSel").value; if (v && v !== S.station) { S.station = v; loadStation(); } };
  document.querySelectorAll("[data-step]").forEach((b) => b.onclick = () => {
    S.k = Math.max(0, Math.min(S.meta.issue_times.length - 1, S.k + parseInt(b.dataset.step, 10))); loadView(false); });
  $("notable").onchange = () => { if ($("notable").value) { S.k = +$("notable").value; loadView(true); } };
  ["rain", "sea"].forEach((id) => $(id).oninput = wiLabels);
  $("rain").max = Math.floor(S.meta.a_max_mm); $("sea").max = Math.floor(S.meta.sea_range_cm[1]);
  $("runWi").onclick = runWhatif;
  $("resetWi").onclick = () => { S.curves = S.curves.filter((c) => !c.id.startsWith("wi:")); $("wiOut").innerHTML = ""; drawChart(); };
  $("clearCurves").onclick = () => { S.curves = []; drawChart(); renderDrivers(); $("wiOut").querySelectorAll("input[type=checkbox]").forEach((cb) => { cb.checked = false; cb.nextElementSibling.style.background = "#cbd5e1"; }); };
  $("showObs").onchange = drawChart;
  $("longHist").onchange = () => loadStation();
  $("tabs").onclick = (ev) => { const b = ev.target.closest("button"); if (b) switchTab(b.dataset.tab); };
  $("chips").onclick = (ev) => { const b = ev.target.closest(".chip"); if (b) send(b.dataset.q); };
  $("send").onclick = () => send();
  $("ask").onkeydown = (ev) => { if (ev.key === "Enter" && !ev.shiftKey) { ev.preventDefault(); send(); } };
  $("clearChat").onclick = () => { $("msgs").innerHTML = ""; S.hist = []; welcome(); };
  welcome();
  initChart();
  initMap();
  await loadView(!S.station);
  llmStatus(); setInterval(llmStatus, 30000);
}
boot().catch((e) => { document.body.insertAdjacentHTML("afterbegin", `<div class="err" style="padding:12px">${esc(e.message)}</div>`); });
