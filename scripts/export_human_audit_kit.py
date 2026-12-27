"""Export a strictly double-blind human audit kit for two independent raters.

Reads the archived blind audit pools:
  - results/vleg_cr_v2_a800/unsw28_binary_qwen2.5_32b-instruct/human_audit_blind.csv
  - results/vleg_cr_v2_a800/cicids2017_binary_qwen2.5_32b-instruct/human_audit_blind.csv

Produces under `docs/human_audit/` (without ever reading or embedding answer keys):
  - rater1_blind_sheet.csv       (UTF-8 with BOM for Excel/WPS)
  - rater2_blind_sheet.csv       (UTF-8 with BOM for Excel/WPS)
  - blind_audit_form.html        (self-contained offline browser form)
  - AUDIT_INSTRUCTIONS.md        (bilingual rubric + feature glossary)
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "docs" / "human_audit"

SOURCES = [
    ("UNSW-NB15", "U", ROOT / "results/vleg_cr_v2_a800/unsw28_binary_qwen2.5_32b-instruct/human_audit_blind.csv"),
    ("CICIDS2017", "C", ROOT / "results/vleg_cr_v2_a800/cicids2017_binary_qwen2.5_32b-instruct/human_audit_blind.csv"),
]


def load_blind_items() -> list[dict[str, str]]:
    items: list[dict[str, str]] = []
    for dataset_name, prefix, csv_path in SOURCES:
        with csv_path.open(encoding="utf-8", newline="") as f:
            for idx, row in enumerate(csv.DictReader(f), start=1):
                items.append(
                    {
                        "item_no": f"{prefix}-{idx:02d}",
                        "dataset": dataset_name,
                        "audit_id": row["audit_id"].strip(),
                        "predicted_class": row["predicted_class"].strip(),
                        "rule_text": row["rule_text"],
                        "support_tp": row.get("support_tp", "").strip(),
                        "support_fp": row.get("support_fp", "").strip(),
                    }
                )
    return items


def write_rater_csv(items: list[dict[str, str]], rater_tag: str, dest: Path) -> None:
    fieldnames = [
        "item_no",
        "dataset",
        "audit_id",
        "predicted_class",
        "support_info",
        "rule_text",
        f"{rater_tag}_readability_1to5",
        f"{rater_tag}_protocol_plausibility_1to5",
        f"{rater_tag}_soc_actionable_1to5",
        "notes",
    ]
    with dest.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for it in items:
            sup = ""
            if it["support_tp"] or it["support_fp"]:
                sup = f"TP={it['support_tp']}, FP={it['support_fp']}"
            writer.writerow(
                {
                    "item_no": it["item_no"],
                    "dataset": it["dataset"],
                    "audit_id": it["audit_id"],
                    "predicted_class": it["predicted_class"],
                    "support_info": sup,
                    "rule_text": it["rule_text"],
                    f"{rater_tag}_readability_1to5": "",
                    f"{rater_tag}_protocol_plausibility_1to5": "",
                    f"{rater_tag}_soc_actionable_1to5": "",
                    "notes": "",
                }
            )


def build_html(items: list[dict[str, str]]) -> str:
    # Escape </script> defensively when embedding JSON in HTML.
    items_json = json.dumps(items, ensure_ascii=False).replace("</", "<\\/")
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Network IDS Symbolic Artifact Blind Audit (38 Items)</title>
<style>
  :root {{
    --bg: #f6f8fb;
    --card: #ffffff;
    --border: #dce3ee;
    --text: #1f2937;
    --muted: #64748b;
    --primary: #2563eb;
    --primary-soft: #eff6ff;
    --ok: #15803d;
    --ok-soft: #dcfce7;
    --warn: #b45309;
    --warn-soft: #fef3c7;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.55;
  }}
  header {{
    position: sticky;
    top: 0;
    z-index: 20;
    background: #0f172a;
    color: #f8fafc;
    padding: 14px 20px;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.18);
  }}
  .header-inner {{
    max-width: 1080px;
    margin: 0 auto;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
  }}
  .title-block h1 {{
    margin: 0;
    font-size: 18px;
    font-weight: 700;
  }}
  .title-block p {{
    margin: 2px 0 0;
    font-size: 12px;
    color: #cbd5e1;
  }}
  .toolbar {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 10px;
  }}
  select, button {{
    font: inherit;
    border-radius: 8px;
    border: 1px solid #334155;
    padding: 7px 12px;
    cursor: pointer;
  }}
  select {{
    background: #1e293b;
    color: #f8fafc;
  }}
  .btn-primary {{
    background: #2563eb;
    border-color: #2563eb;
    color: #fff;
    font-weight: 600;
  }}
  .btn-primary:hover {{ background: #1d4ed8; }}
  .btn-secondary {{
    background: #1e293b;
    color: #f8fafc;
  }}
  .btn-secondary:hover {{ background: #334155; }}
  .progress-pill {{
    background: #1e293b;
    border: 1px solid #334155;
    border-radius: 999px;
    padding: 6px 12px;
    font-size: 13px;
    font-weight: 600;
  }}
  .progress-pill.done {{
    background: #14532d;
    border-color: #22c55e;
    color: #dcfce7;
  }}
  main {{
    max-width: 1080px;
    margin: 20px auto 64px;
    padding: 0 16px;
  }}
  details.guide {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 14px 18px;
    margin-bottom: 18px;
  }}
  details.guide summary {{
    font-weight: 700;
    cursor: pointer;
    color: #0f172a;
  }}
  .rubric-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
    gap: 12px;
    margin-top: 12px;
  }}
  .rubric-box {{
    background: #f8fafc;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 12px;
    font-size: 13px;
  }}
  .rubric-box h3 {{
    margin: 0 0 6px;
    font-size: 14px;
    color: #1e3a8a;
  }}
  .glossary {{
    margin-top: 12px;
    font-size: 12.5px;
    color: #334155;
    background: #f8fafc;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 12px;
  }}
  .glossary code {{
    background: #e2e8f0;
    padding: 1px 4px;
    border-radius: 4px;
    font-size: 12px;
  }}
  .filter-bar {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    margin-bottom: 14px;
    font-size: 13px;
    color: var(--muted);
  }}
  .filter-tabs {{
    display: flex;
    gap: 6px;
    flex-wrap: wrap;
  }}
  .tab-btn {{
    background: var(--card);
    color: var(--text);
    border: 1px solid var(--border);
    padding: 5px 11px;
    font-size: 13px;
  }}
  .tab-btn.active {{
    background: var(--primary);
    color: #fff;
    border-color: var(--primary);
  }}
  .card {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px 18px;
    margin-bottom: 14px;
    transition: border-color 0.15s ease;
  }}
  .card.scored {{
    border-left: 4px solid #16a34a;
  }}
  .card-head {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    margin-bottom: 10px;
  }}
  .badges {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
  }}
  .badge {{
    font-size: 12px;
    font-weight: 600;
    padding: 2px 9px;
    border-radius: 999px;
    background: #e2e8f0;
    color: #1e293b;
  }}
  .badge.ds-unsw {{ background: #dbeafe; color: #1e40af; }}
  .badge.ds-cic {{ background: #ede9fe; color: #5b21b6; }}
  .badge.cls {{ background: #f1f5f9; color: #334155; }}
  .badge.sup {{ background: #ecfdf5; color: #065f46; }}
  .status-dot {{
    font-size: 12px;
    font-weight: 600;
    color: var(--warn);
  }}
  .card.scored .status-dot {{
    color: var(--ok);
  }}
  pre.artifact {{
    margin: 0 0 14px;
    padding: 12px 14px;
    background: #0f172a;
    color: #e2e8f0;
    border-radius: 8px;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 12.8px;
    line-height: 1.5;
    white-space: pre-wrap;
    word-break: break-word;
    overflow-x: auto;
  }}
  .axes {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
    gap: 12px;
  }}
  .axis-box {{
    background: #f8fafc;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 9px 11px;
  }}
  .axis-label {{
    font-size: 13px;
    font-weight: 600;
    margin-bottom: 7px;
    color: #1e293b;
  }}
  .axis-sub {{
    font-weight: 400;
    color: var(--muted);
    font-size: 11.5px;
    display: block;
  }}
  .scale-row {{
    display: flex;
    gap: 6px;
  }}
  .score-btn {{
    flex: 1;
    padding: 6px 0;
    border-radius: 6px;
    border: 1px solid #cbd5e1;
    background: #fff;
    color: #334155;
    font-weight: 600;
    font-size: 13px;
    transition: all 0.1s ease;
  }}
  .score-btn:hover {{
    border-color: var(--primary);
    color: var(--primary);
  }}
  .score-btn.selected {{
    background: var(--primary);
    border-color: var(--primary);
    color: #fff;
  }}
  .notes-row {{
    margin-top: 10px;
  }}
  .notes-row input {{
    width: 100%;
    padding: 7px 10px;
    border: 1px solid var(--border);
    border-radius: 6px;
    font: inherit;
    font-size: 12.5px;
  }}
  .toast {{
    position: fixed;
    right: 20px;
    bottom: 20px;
    background: #0f172a;
    color: #fff;
    padding: 10px 16px;
    border-radius: 8px;
    font-size: 13px;
    opacity: 0;
    pointer-events: none;
    transition: opacity 0.2s ease;
    box-shadow: 0 4px 14px rgba(0, 0, 0, 0.25);
  }}
  .toast.show {{ opacity: 1; }}
</style>
</head>
<body>
<header>
  <div class="header-inner">
    <div class="title-block">
      <h1>网络流量入侵检测符号规则双盲人工评审表 (38 条)</h1>
      <p>完全盲评（不含任何方法名称）· 自动本地保存 · 请两位评审员独立完成</p>
    </div>
    <div class="toolbar">
      <label for="raterSelect" style="font-size:13px;">评审员身份：</label>
      <select id="raterSelect">
        <option value="rater1">Rater 1 (评审员 1)</option>
        <option value="rater2">Rater 2 (评审员 2)</option>
      </select>
      <span id="progressPill" class="progress-pill">已完成 0 / 38</span>
      <button id="copyBtn" class="btn-secondary" type="button">复制 CSV 结果</button>
      <button id="exportBtn" class="btn-primary" type="button">导出 CSV 文件</button>
    </div>
  </div>
</header>

<main>
  <details class="guide" open>
    <summary>评分标准与字段速查（点击可折叠 / 展开）</summary>
    <div class="rubric-grid">
      <div class="rubric-box">
        <h3>1. 可读性 (Readability, 1–5)</h3>
        <div><b>1 分</b>：冗长、嵌套混乱或难以看懂条件含义。</div>
        <div><b>3 分</b>：结构尚清晰，但需花时间对照字段或追踪多条分支。</div>
        <div><b>5 分</b>：一眼即可读懂触发逻辑，简洁明了无冗余。</div>
      </div>
      <div class="rubric-box">
        <h3>2. 协议合理性 (Protocol Plausibility, 1–5)</h3>
        <div><b>1 分</b>：阈值/条件明显违背网络协议常识，或属于脆弱的巧合切分（如只卡单一冷门数值）。</div>
        <div><b>3 分</b>：大体合理但缺乏方向对称性/时序解释，或逻辑较片面。</div>
        <div><b>5 分</b>：清晰体现真实网络行为机理（如收发包/字节非对称、TTL 路径差、握手/包间隔抖动等）。</div>
      </div>
      <div class="rubric-box">
        <h3>3. SOC 可操作性 (SOC Actionability, 1–5)</h3>
        <div><b>1 分</b>：难以直接写入 SIEM/防火墙规则，误报风险不可控或无法人工审计核验。</div>
        <div><b>3 分</b>：可作为辅助参考，但需安全分析师大量改写才能上线或排查。</div>
        <div><b>5 分</b>：可直接用于 Tier-1 SOC 告警核验、工单解释或规则调优（含明确判定依据或覆盖支撑）。</div>
      </div>
    </div>
    <div class="glossary">
      <b>常用字段速查：</b>
      <b>UNSW-NB15</b>：<code>sttl/dttl</code> 源/目的 TTL，<code>sbytes/dbytes</code> 源/目的字节数，<code>spkts/dpkts</code> 源/目的包数，<code>sload/dload</code> 源/目的比特率，<code>smean/dmean</code> 平均包长，<code>tcprtt/synack/ackdat</code> TCP 握手时延，<code>sinpkt/sjit</code> 发包间隔/抖动，<code>class: 0=BENIGN, 1=MALICIOUS</code>。<br/>
      <b>CICIDS2017</b>：<code>Total Fwd/Backward Packets</code> 双向包数，<code>Total Length of Fwd/Bwd Packets</code> 双向总字节，<code>Fwd/Bwd Packet Length Mean</code> 平均包长，<code>Flow IAT Mean/Std</code> 包到达间隔均值/标准差，<code>Flow Bytes/s, Flow Packets/s</code> 速率，<code>SYN/ACK Flag Count</code> 标志位计数，<code>Destination Port</code> 目的端口，<code>class: 0=BENIGN, 1=MALICIOUS</code>。
    </div>
  </details>

  <div class="filter-bar">
    <div class="filter-tabs">
      <button class="tab-btn active" data-filter="all" type="button">全部 (38)</button>
      <button class="tab-btn" data-filter="UNSW-NB15" type="button">UNSW-NB15 (19)</button>
      <button class="tab-btn" data-filter="CICIDS2017" type="button">CICIDS2017 (19)</button>
      <button class="tab-btn" data-filter="unscored" type="button">仅看未打分</button>
    </div>
    <div>提示：两条数据均已去标识化随机打乱；请独立打分，勿与另一位评审员讨论。</div>
  </div>

  <div id="cardsContainer"></div>
</main>

<div id="toast" class="toast"></div>

<script>
const ITEMS = {items_json};
const AXES = [
  {{ key: "readability_1to5", label: "可读性 (Readability)", sub: "结构简洁直观、易人工复核" }},
  {{ key: "protocol_plausibility_1to5", label: "协议合理性 (Protocol Plausibility)", sub: "符合真实 TCP/UDP 行为机理" }},
  {{ key: "soc_actionable_1to5", label: "SOC 可操作性 (SOC Actionability)", sub: "可用于告警分诊、审计或策略调优" }},
];

let currentRater = document.getElementById("raterSelect").value;
let currentFilter = "all";

function storageKey() {{
  return "ids_blind_audit_v1_" + currentRater;
}}

function loadState() {{
  try {{
    return JSON.parse(localStorage.getItem(storageKey()) || "{{}}");
  }} catch {{
    return {{}};
  }}
}}

function saveState(state) {{
  localStorage.setItem(storageKey(), JSON.stringify(state));
}}

function isItemComplete(entry) {{
  if (!entry) return false;
  return AXES.every(a => Number.isInteger(entry[a.key]) && entry[a.key] >= 1 && entry[a.key] <= 5);
}}

function showToast(msg) {{
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.classList.add("show");
  setTimeout(() => el.classList.remove("show"), 2400);
}}

function escapeHtml(s) {{
  return String(s)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}}

function render() {{
  const state = loadState();
  const container = document.getElementById("cardsContainer");
  let completed = 0;
  for (const it of ITEMS) {{
    if (isItemComplete(state[it.item_no])) completed++;
  }}
  const pill = document.getElementById("progressPill");
  pill.textContent = `已完成 ${{completed}} / ${{ITEMS.length}}`;
  pill.classList.toggle("done", completed === ITEMS.length);

  const visible = ITEMS.filter(it => {{
    if (currentFilter === "unscored") return !isItemComplete(state[it.item_no]);
    if (currentFilter === "UNSW-NB15" || currentFilter === "CICIDS2017") return it.dataset === currentFilter;
    return true;
  }});

  if (visible.length === 0) {{
    container.innerHTML = '<div class="card" style="text-align:center;color:#15803d;font-weight:600;">当前筛选下所有条目均已完成打分！可点击右上角导出或复制 CSV 结果。</div>';
    return;
  }}

  container.innerHTML = visible.map(it => {{
    const entry = state[it.item_no] || {{}};
    const done = isItemComplete(entry);
    const dsCls = it.dataset === "UNSW-NB15" ? "ds-unsw" : "ds-cic";
    const supBadge = (it.support_tp || it.support_fp)
      ? `<span class="badge sup">Support: TP=${{escapeHtml(it.support_tp)}}, FP=${{escapeHtml(it.support_fp)}}</span>`
      : "";
    const axesHtml = AXES.map(ax => {{
      const val = entry[ax.key] || 0;
      const btns = [1, 2, 3, 4, 5].map(n =>
        `<button type="button" class="score-btn ${{val === n ? 'selected' : ''}}" data-item="${{it.item_no}}" data-axis="${{ax.key}}" data-val="${{n}}">${{n}}</button>`
      ).join("");
      return `
        <div class="axis-box">
          <div class="axis-label">${{ax.label}}<span class="axis-sub">${{ax.sub}}</span></div>
          <div class="scale-row">${{btns}}</div>
        </div>
      `;
    }}).join("");

    return `
      <section class="card ${{done ? 'scored' : ''}}" data-card="${{it.item_no}}">
        <div class="card-head">
          <div class="badges">
            <span class="badge">${{it.item_no}}</span>
            <span class="badge ${{dsCls}}">${{it.dataset}}</span>
            <span class="badge cls">Target: ${{escapeHtml(it.predicted_class)}}</span>
            ${{supBadge}}
          </div>
          <span class="status-dot">${{done ? "✓ 已完成" : "○ 待打分"}}</span>
        </div>
        <pre class="artifact">${{escapeHtml(it.rule_text.trim())}}</pre>
        <div class="axes">${{axesHtml}}</div>
        <div class="notes-row">
          <input type="text" placeholder="可选备注（如发现逻辑问题或亮点，可留空）" data-note="${{it.item_no}}" value="${{escapeHtml(entry.notes || '')}}" />
        </div>
      </section>
    `;
  }}).join("");
}}

document.getElementById("cardsContainer").addEventListener("click", (e) => {{
  const btn = e.target.closest(".score-btn");
  if (!btn) return;
  const itemNo = btn.dataset.item;
  const axis = btn.dataset.axis;
  const val = parseInt(btn.dataset.val, 10);
  const state = loadState();
  state[itemNo] = state[itemNo] || {{}};
  state[itemNo][axis] = val;
  saveState(state);
  render();
}});

document.getElementById("cardsContainer").addEventListener("input", (e) => {{
  const inp = e.target.closest("input[data-note]");
  if (!inp) return;
  const itemNo = inp.dataset.note;
  const state = loadState();
  state[itemNo] = state[itemNo] || {{}};
  state[itemNo].notes = inp.value;
  saveState(state);
}});

document.getElementById("raterSelect").addEventListener("change", (e) => {{
  currentRater = e.target.value;
  render();
  showToast(`已切换至 ${{currentRater === 'rater1' ? 'Rater 1' : 'Rater 2'}}`);
}});

document.querySelectorAll(".tab-btn").forEach(btn => {{
  btn.addEventListener("click", () => {{
    document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    currentFilter = btn.dataset.filter;
    render();
  }});
}});

function csvEscape(v) {{
  const s = String(v == null ? "" : v);
  return /[",\\n\\r]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s;
}}

function buildCsv() {{
  const state = loadState();
  const cols = [
    "item_no", "dataset", "audit_id",
    `${{currentRater}}_readability_1to5`,
    `${{currentRater}}_protocol_plausibility_1to5`,
    `${{currentRater}}_soc_actionable_1to5`,
    "notes"
  ];
  const lines = [cols.join(",")];
  let missing = [];
  for (const it of ITEMS) {{
    const entry = state[it.item_no] || {{}};
    if (!isItemComplete(entry)) missing.push(it.item_no);
    lines.push([
      it.item_no,
      it.dataset,
      it.audit_id,
      entry.readability_1to5 || "",
      entry.protocol_plausibility_1to5 || "",
      entry.soc_actionable_1to5 || "",
      entry.notes || ""
    ].map(csvEscape).join(","));
  }}
  return {{ csv: lines.join("\\n") + "\\n", missing }};
}}

document.getElementById("exportBtn").addEventListener("click", () => {{
  const {{ csv, missing }} = buildCsv();
  if (missing.length > 0) {{
    const ok = confirm(`还有 ${{missing.length}} 条未完成打分（如 ${{missing.slice(0, 5).join(", ")}}）。确定先导出吗？`);
    if (!ok) return;
  }}
  const blob = new Blob(["\\ufeff" + csv], {{ type: "text/csv;charset=utf-8;" }});
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `${{currentRater}}_scores.csv`;
  a.click();
  URL.revokeObjectURL(url);
  showToast(`已导出 ${{currentRater}}_scores.csv`);
}});

document.getElementById("copyBtn").addEventListener("click", async () => {{
  const {{ csv, missing }} = buildCsv();
  if (missing.length > 0) {{
    const ok = confirm(`还有 ${{missing.length}} 条未完成打分。确定先复制吗？`);
    if (!ok) return;
  }}
  try {{
    await navigator.clipboard.writeText(csv);
    showToast(`已复制 ${{currentRater}} CSV 结果到剪贴板！`);
  }} catch {{
    prompt("请手动全选复制以下 CSV 文本：", csv);
  }}
}});

render();
</script>
</body>
</html>
"""


def build_instructions() -> str:
    return """# 双盲人工可读性与 SOC 实用性评审说明（Reviewer 4 #17）

本评审套件用于对网络入侵检测符号产物进行**严格双盲人工评估**（共 38 条：UNSW-NB15 19 条 + CICIDS2017 19 条）。所有方法名称均已剥离并随机打乱，答案映射仅保存在独立的 `human_audit_answer_key.json` 中（评审期间请勿查看）。

## 一、推荐评审流程（约 10–15 分钟 / 人）

邀请 **2 位独立评审员**（具备网络协议/网络安全或 SOC 背景），互不交流、各自独立完成以下任选一种方式：

### 方式 1（最省事，推荐）：使用离线网页打分表
1. 将 `docs/human_audit/blind_audit_form.html` 发给两位评审员（单文件，双击用 Chrome/Edge/Safari 即可离线打开，无需联网或安装环境）。
2. 评审员 1 在右上角选 **Rater 1**，评审员 2 选 **Rater 2**。
3. 逐条点击 1–5 分（每条 3 个维度，自动保存本地进度），全部 38 条完成后点击右上角 **「导出 CSV 文件」**（分别得到 `rater1_scores.csv` 和 `rater2_scores.csv`）或 **「复制 CSV 结果」**发回汇总。

### 方式 2：使用 Excel / WPS 表格
1. 将 `docs/human_audit/rater1_blind_sheet.csv` 发给评审员 1，将 `docs/human_audit/rater2_blind_sheet.csv` 发给评审员 2（已带 UTF-8 BOM，Excel/WPS 可直接打开无乱码）。
2. 在各自的三列打分列中填入整数 `1`–`5`，保存发回即可。

## 二、评分维度与 1–5 分锚点标准

| 维度 | 1 分（很差） | 3 分（一般） | 5 分（优秀） |
| :--- | :--- | :--- | :--- |
| **1. 可读性 (Readability)** | 冗长、多分支嵌套难追踪，或难以快速理解条件逻辑 | 结构尚清楚，但需要反复对照字段或理清多层分支 | 条件简洁明了、一眼看懂触发逻辑，无明显冗余 |
| **2. 协议合理性 (Protocol Plausibility)** | 条件违背网络协议常识，或仅是脆弱的数值巧合切分 | 大体合理但缺少方向对称性/时序解释，或逻辑较片面 | 清晰刻画真实网络行为机理（收发包/字节非对称、TTL 路径差、握手/包间隔抖动等） |
| **3. SOC 可操作性 (SOC Actionability)** | 无法直接转化为 SIEM/告警核验逻辑，误报风险不可控 | 可作辅助参考，但需安全分析师大幅改写后才能落地 | 可直接用于 Tier-1 SOC 告警核验、工单解释或规则调优 |

## 三、数据回填与自动统计

收集齐 `rater1_scores.csv` 与 `rater2_scores.csv` 后，运行：

```bash
python3 scripts/merge_and_score_human_audit.py \\
  --rater1 path/to/rater1_scores.csv \\
  --rater2 path/to/rater2_scores.csv \\
  --write-back
```

脚本将自动：
1. 校验 38 条记录在两位评审员下均完整且位于 `[1, 5]` 区间；
2. 将真实评分写回 `results/vleg_cr_v2_a800/{unsw28,cicids2017}_binary_qwen2.5_32b-instruct/human_audit_blind.csv`；
3. 计算 **UNSW-NB15、CICIDS2017 及 38 条总计**的各方法均值 ± 标准差、Quadratic Weighted Cohen's $\\kappa$、精确/±1 一致率及 Mann–Whitney U 检验结果，并输出可直接填入论文 `main.tex` 第 4.7 节的 LaTeX 表格。
"""


def main() -> None:
    items = load_blind_items()
    assert len(items) == 38, f"Expected 38 blind items, got {len(items)}"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_rater_csv(items, "rater1", OUT_DIR / "rater1_blind_sheet.csv")
    write_rater_csv(items, "rater2", OUT_DIR / "rater2_blind_sheet.csv")
    (OUT_DIR / "blind_audit_form.html").write_text(build_html(items), encoding="utf-8")
    (OUT_DIR / "AUDIT_INSTRUCTIONS.md").write_text(build_instructions(), encoding="utf-8")
    print(f"Exported double-blind human audit kit ({len(items)} items) to {OUT_DIR}")


if __name__ == "__main__":
    main()
