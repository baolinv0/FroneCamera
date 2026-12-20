"""Self-contained FrontCamera report.

Port the October evidence report's escaped anchors, coverage matrix and linked
counterexamples. Render the same snapshot as the workstation, without running
a second assessor or requiring reviews. No original paths, EXIF or API calls.
"""

from __future__ import annotations

import base64
import html
from pathlib import Path
from typing import Any

_STATE = {
    "measured": "已量测",
    "review": "待看图",
    "not_applicable": "不适用",
    "insufficient": "证据不足",
}
_DECISION = {
    "accepted": "采纳",
    "corrected": "修正",
    "rejected": "驳回",
    "insufficient": "证据不足",
}
_VOTE = {
    "left": "左图",
    "right": "右图",
    "tie": "相近",
    "tradeoff": "各有取舍",
    "insufficient": "证据不足",
}
_ORIGIN = {"detected": "自动候选", "imported": "导入框", "manual": "人工标框"}
_PART = {
    "eyes": "双眼",
    "left_cheek": "左颊",
    "right_cheek": "右颊",
    "forehead": "额头",
    "chin_neck": "下颌及颈部",
}


def _text(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _anchor(value: Any) -> str:
    return "e-" + str(value).encode().hex()


def _links(ids: list[str]) -> str:
    return " ".join(f'<a href="#{_anchor(key)}">{_text(key)}</a>' for key in ids)


def _n(value: float | None, spec: str = ".4f") -> str:
    return format(value, spec) if value is not None else "—"


def _preview(root: Path, relative: str) -> str:
    media = (root / "media").resolve()
    path = (root / relative).resolve()
    if (
        not media.is_relative_to(root.resolve())
        or not path.is_relative_to(media)
        or path.suffix.lower() != ".jpg"
    ):
        raise ValueError("invalid preview path")
    data = path.read_bytes()
    if not data.startswith(b"\xff\xd8"):
        raise ValueError("expected JPEG preview")
    return "data:image/jpeg;base64," + base64.b64encode(data).decode("ascii")


def _box(box: list[int], slot: dict, label: str, part: bool = False) -> str:
    x, y, w, h = box
    width, height = slot["width"], slot["height"]
    style = f"left:{100 * x / width:.4f}%;top:{100 * y / height:.4f}%;width:{100 * w / width:.4f}%;height:{100 * h / height:.4f}%"
    return f'<i class="{"part" if part else "face"}" style="{style}" title="{_text(label)}">{"" if part else _text(label)}</i>'


def _photo(slot: dict, root: Path, key: str) -> str:
    device = _text(slot["device"])
    if slot["kind"] == "missing":
        return f'<figure><b>{device}</b><div class="absent">缺图</div><figcaption>保留空位</figcaption></figure>'
    boxes = []
    caption = [f"全图 {_n(slot['whole']['y'])}"]
    for face in slot["faces"]:
        boxes.append(_box(face["bbox"], slot, face["id"]))
        boxes.extend(
            _box(box, slot, _PART.get(name, name), True)
            for name, box in face.get("parts", {}).items()
        )
        caption.append(f"{_text(face['id'])} {_n(face['metrics']['y'])}")
    tag = "DNG 预览" if slot["kind"] == "dng_preview" else _ORIGIN.get(slot.get("origin", ""), "")
    return f"""<figure><b>{device}</b><small>{tag}</small>
    <button type="button" class="preview" title="展开预览"><img loading="lazy" alt="{_text(key)} · {device} · {_text(slot["asset_id"])}" src="{_preview(root, slot["preview"])}">{"".join(boxes)}</button>
    <figcaption>{"<br>".join(caption)}</figcaption></figure>"""


def _region(name: str, metrics: dict, box: list[int] | None = None) -> str:
    if not metrics:
        return ""
    coords = f"<small>{_text(', '.join(map(str, box)))}</small>" if box else ""
    fields = [
        _n(metrics.get("y"), ".6f"),
        _n(metrics.get("yp")),
        " / ".join(_n(metrics.get(p), ".3f") for p in ("p10", "p50", "p90")),
        " / ".join(_n(metrics.get(p), ".2%") for p in ("shadow", "clip")),
        _n(metrics.get("sat"), ".3f"),
        " / ".join(_n(metrics.get(p), ".1f") for p in ("L", "a", "b")),
        " / ".join(_n(metrics.get(p), ".2f") for p in ("detail", "noise")),
        _n(metrics.get("sample_stride"), "d"),
    ]
    return f"<tr><th>{_text(name)}{coords}</th><td>" + "</td><td>".join(fields) + "</td></tr>"


def _regions(slots: list[dict]) -> str:
    rows = []
    for slot in slots:
        if slot["kind"] == "missing":
            continue
        warnings = " · ".join(map(_text, slot.get("warnings", [])))
        embedded = slot.get("preview_sha256")
        if embedded:
            warnings += " · 内嵌 JPEG SHA-256 " + _text(embedded)
        rows.append(f"""<tr><th class="source" colspan="9">{_text(slot["device"])} · {_text(slot["asset_id"])} · {_text(slot["width"])} × {_text(slot["height"])}
        <small>SHA-256 {_text(slot.get("sha256", "—"))}　{warnings}</small></th></tr>""")
        rows.append(_region("全图", slot["whole"]))
        if slot["faces"]:
            rows.append(_region("背景", slot.get("background", {})))
        for face in slot["faces"]:
            person = face["id"]
            rows.append(_region(person, face["metrics"], face["bbox"]))
            rows.append(_region(f"{person} 近邻", face.get("ring", {})))
            for part, metrics in face.get("part_metrics", {}).items():
                rows.append(
                    _region(
                        f"{person} {_PART.get(part, part)}",
                        metrics,
                        face.get("parts", {}).get(part),
                    )
                )
    return f"""<details><summary>原图区域测量表与文件指纹</summary>
    <p>坐标依次为校正方向后的左上角 x、y、宽、高，单位为像素。展开对照样张可检查框选位置。</p>
    <div class="scroll"><table class="regions"><thead><tr><th>区域</th><th>线性 Y</th><th>Y′</th><th>P10 / P50 / P90</th><th>暗部 / 高光</th>
    <th>饱和度</th><th>L* / a* / b*</th><th>细节 / 残差</th><th>步长</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div></details>"""


def _records(scene: dict, records: list[dict], blind: bool) -> str:
    label = "独立盲评" if blind else "人工复核"
    dimensions = {d["id"]: d for d in scene["analysis"]["dimensions"]}
    items = []
    for item in records:
        if item["scene"] != scene["id"] or item["revision"] != scene["revision"]:
            continue
        dim = dimensions.get(item["dimension"], {})
        person = "整图" if item["person"] == "scene" else item["person"]
        decision = _VOTE[item["vote"]] if blind else _DECISION[item["decision"]]
        if blind and item["dimension"] == "d01" and person != "整图":
            decision = {"left": "左图人脸更亮", "right": "右图人脸更亮"}.get(item["vote"], decision)
        note = item.get("note") or "无补充说明"
        if not blind and item["decision"] == "accepted":
            note = " ".join([dim.get("finding", ""), dim.get("evidence", ""), note]).strip()
        items.append(f"""<li><b>{decision}</b>　{_text(dim.get("name", item["dimension"]))} · {_text(person)} · 左图 {_text(item["left"])} / 右图 {_text(item["right"])} · {_text(item["reviewer"])}
        <div class="note">{_text(note)}</div></li>""")
    if not items:
        return ""
    return f'<div class="human"><strong>{label}</strong><ul>{"".join(items)}</ul></div>'


def _scene(scene: dict, run: dict, root: Path) -> str:
    analysis = scene["analysis"]
    photos = "".join(_photo(slot, root, scene["id"]) for slot in scene["slots"])
    records = _records(scene, run.get("reviews", []), False) + _records(
        scene, run.get("votes", []), True
    )
    rows = "".join(
        f"""<tr><th>{_text(d["name"])}<small>{_text(d["id"]).upper()} · {_STATE[d["state"]]}</small></th>
        <td>{_text(d["finding"])}</td><td>{_text(d["evidence"])}</td><td>{_text(d["action"])}</td></tr>"""
        for d in analysis["dimensions"]
    )
    return f"""<section class="scene" id="{_anchor(scene["id"])}">
    <div class="sub"><span>{_text(scene["family"])}　/　{_text(scene.get("challenge", ""))}</span><a href="#index">场景索引 ↑</a></div>
    <h2>{_text(scene["id"])}　{_text(scene["title"])}</h2>
    <p>{_text(analysis["comparability"])}</p>
    <div class="gallery">{photos}</div>
    <p class="hint">图下为全图与人脸区域线性 Y 均值。点击样张放大，原像素裁剪请在工作台查看。</p>
    <div class="points"><strong>画面表现</strong><span>{_text(analysis["summary"])}</span>
    <strong>质量取舍</strong><span>{_text(analysis["tradeoff"])}</span><strong>ISP 排查</strong><span>{_text(analysis["action"])}</span></div>
    {records or '<p class="hint">本组仅含自动分析，暂无人工记录。</p>'}
    <details open><summary>主比较对 · 十维自动检查</summary>
    <div class="scroll"><table class="dim"><thead><tr><th>维度与状态</th><th>观察</th><th>证据与限制</th><th>下一步</th></tr></thead><tbody>{rows}</tbody></table></div>
    </details>{_regions(scene["slots"])}
    <small class="rev">场景版本　{_text(scene["revision"])}</small></section>"""


def _list(items: list[str]) -> str:
    if not items:
        return '<p class="hint">暂无可报告项</p>'
    return "<ul>" + "".join(f"<li>{_text(item)}</li>" for item in items) + "</ul>"


def _layers(run: dict) -> str:
    slots = [slot for scene in run["scenes"] for slot in scene["slots"]]
    measured = [slot for slot in slots if slot["kind"] != "missing"]
    missing = [
        f"{scene['id']} · {slot['device']}"
        for scene in run["scenes"]
        for slot in scene["slots"]
        if slot["kind"] == "missing"
    ]
    previews = [
        f"{scene['id']} · {slot['device']}"
        for scene in run["scenes"]
        for slot in scene["slots"]
        if slot["kind"] == "dng_preview"
    ]
    n_faces = sum(len(slot["faces"]) for slot in measured)
    n_parts = sum(len(face.get("part_metrics", {})) for slot in measured for face in slot["faces"])
    origins = [
        f"{name} {count}"
        for code, name in _ORIGIN.items()
        if (count := sum(len(slot["faces"]) for slot in measured if slot.get("origin") == code))
    ]
    origin_note = "、".join(origins) + "，" if origins else ""
    v = run.get("validation", {})
    eligible = v.get("eligible", 0)
    rate = _n(v.get("agreement"), ".1%") if eligible else "未测"
    status = [
        (
            "设备对比",
            f"{len(run['scenes'])} 组 / {len(run['devices'])} 个来源",
            f"覆盖 {len(run['summary']['families'])} 个场景族，收到 {len(measured)} / {len(slots)} 张图。",
        ),
        (
            "共享 IQA 量测",
            f"{n_faces} 个人脸框",
            f"{origin_note}共 {n_parts} 个局部区域。",
        ),
        (
            "亮度方向一致性",
            rate,
            f"{v.get('votes', 0)} 条盲评，{eligible} 条可比。另有 {v.get('reviews', 0)} 条复核。",
        ),
    ]
    cards = "".join(
        f"<div><small>{name}</small><b>{value}</b><span>{desc}</span></div>"
        for name, value, desc in status
    )
    notes = []
    if missing:
        notes.append("缺图　" + "、".join(missing))
    if previews:
        notes.append("仅测 DNG 内嵌预览　" + "、".join(previews))
    if not v.get("reviews"):
        notes.append("暂无人工复核，客观量测和自动预评可独立阅读。")
    else:
        notes.append(
            "自动观察保留供追溯。人工意见按场景单独列示，已驳回或修正的原判断不计为人工采纳。"
        )
    return f'<div class="cards">{cards}</div><p class="notice">{"<br>".join(map(_text, notes))}</p>'


def _review_summary(run: dict) -> str:
    """Display human decisions separately. Keep corrected and rejected cases visible."""
    versions = {scene["id"]: scene["revision"] for scene in run["scenes"]}
    current = [r for r in run.get("reviews", []) if r["revision"] == versions.get(r["scene"])]
    rows = []
    for kind, name in _DECISION.items():
        scenes = [r["scene"] for r in current if r["decision"] == kind]
        if scenes:
            rows.append(
                f"<tr><th>{name}</th><td>{len(scenes)}</td><td>{_links(list(dict.fromkeys(scenes)))}</td></tr>"
            )
    if not rows:
        return ""
    return f"""<section><h2>人工复核汇总</h2><p>按当前场景版本逐条统计。复核结论和修订原文见对应组号，独立盲评另列。</p>
    <table><thead><tr><th>复核意见</th><th>记录数</th><th>对应场景</th></tr></thead><tbody>{"".join(rows)}</tbody></table></section>"""


def _matrix(run: dict) -> str:
    """Show signed differences already produced by the shared decision engine."""
    devices = run["devices"]
    scale = (
        max(
            (
                abs(c["delta_y"])
                for scene in run["scenes"]
                for c in scene["analysis"]["comparisons"]
            ),
            default=0,
        )
        or 1
    )
    headings = "".join(f"<th>{_text(d)}</th>" for d in devices[1:])
    rows = []
    for scene in run["scenes"]:
        values = {(c["person"], c["right"]): c["delta_y"] for c in scene["analysis"]["comparisons"]}
        people = list(dict.fromkeys(p for p, _ in values)) or ["—"]
        for person in people:
            cells = []
            for device in devices[1:]:
                val = values.get((person, device))
                if val is None:
                    cells.append("<td>—</td>")
                    continue
                color = "24,115,116" if val >= 0 else "162,84,22"
                opacity = 0.32 * abs(val) / scale
                cells.append(f'<td style="background:rgba({color},{opacity:.3f})">{val:+.4f}</td>')
            rows.append(
                f"<tr><th>{_links([scene['id']])}　{_text(person)}</th>{''.join(cells)}</tr>"
            )
    return f"""<section><h2>同一人物的脸框亮度差</h2>
    <p>各列为对应来源减去 {_text(devices[0])} 的线性 ΔY。青色为较亮，棕色为较暗，深浅表示差值大小。空项缺少有效对照。点击组号查看样张。</p>
    <div class="scroll"><table class="matrix" style="min-width:{len(devices) * 128}px"><thead><tr><th>组别 / 人物</th>{headings}</tr></thead>
    <tbody>{"".join(rows)}</tbody></table></div></section>"""


def render_report(run: dict, root: Path) -> str:
    """Build an offline, read-only report from the workstation snapshot."""
    title = _text(run["title"])
    summary = run["summary"]
    pair = " 与 ".join(map(_text, run["devices"][:2]))
    scene_links = _links([scene["id"] for scene in run["scenes"]])
    families = "".join(
        f"<tr><th>{_text(f['family'])}</th><td>{_links(f['scenes'])}</td><td>{_text(f['finding'])}</td></tr>"
        for f in summary["families"]
    )
    sections = "".join(_scene(scene, run, root) for scene in run["scenes"])
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>{title} · FrontCamera V1.0</title><style>{_STYLE}</style></head>
<body><main>
<header><div class="sub"><strong>FrontCamera　/　V1.0</strong><span>前摄评测　·　只读报告</span></div>
<h1>{title}</h1><p class="lead">{_text(summary["headline"])}</p>
<p>主比较对为 {pair}。逐图测量涵盖所有可用来源，跨场景结论限于本次样张。</p>
{_layers(run)}</header>
<nav id="index"><div class="jump">{scene_links}</div><div class="tools"><label><input type="checkbox" id="face" checked> 人脸框</label><label><input type="checkbox" id="part"> 局部框</label><a href="#method">口径</a><button id="print" title="打印当前展开的内容">打印</button></div></nav>
{_matrix(run)}{_review_summary(run)}
<section class="summary"><h2>跨场景自动归纳</h2>
<div class="columns"><article><h3>主要差异</h3>{_list(summary["findings"])}</article>
<article><h3>反例与限制</h3>{_list(summary["counterexamples"])}</article>
<article><h3>工程建议</h3>{_list(summary["actions"])}</article></div>
<div class="scroll"><table class="family"><thead><tr><th>场景族</th><th>追溯样张</th><th>组内观察</th></tr></thead><tbody>{families}</tbody></table></div></section>
{sections}
<section id="method"><h2>测量口径与使用边界</h2>
<p>按图像方向和色彩配置归一到 sRGB。无配置图按 sRGB 处理。图中样张为内嵌缩略预览，数字取自解码后的原尺寸图像。DNG 仅使用其内嵌预览，单独标明。</p>
<p>线性 Y 为 sRGB 逆传递后的相对亮度。Y′ 为编码值的加权均值，P10、P50、P90 对应 Y′ 分位数，暗部和高光分别统计 Y′ ≤ 0.02 和 ≥ 0.98 的像素比例。分位数、HSV 饱和度和 CIELAB 均值按表中步长等距采样。</p>
<p>画面左右颊可能因自拍镜像对应不同侧，横竖画幅需先核对方向。导入框与自动候选都可在工作台修正。人脸近邻为框向外各扩 35% 后扣除所有人脸，背景为全部扩展框以外的区域。P 编号只在相同场景内关联，U 编号仅为单图候选。脸框和局部框内可能含毛发与环境，颊部数值只描述框内颜色。灰度拉普拉斯方差和高通残差标准差同时受纹理、锐化、焦点和尺度影响，不能单独判定细节与噪声优劣。</p>
<p>一致性只核对可比盲评中 D01 的人脸亮度方向与自动线性 Y 差，差值在 ±0.01 内视为接近。其他主观偏好与看过预评后的复核分开保留。缺少可比盲评时不估计一致率。以上结果不推断硬件成因或设备总排名。</p>
<small>运行标识　{_text(run["id"])}　·　含实拍人像，请限授权范围使用。</small></section>
</main><dialog><div class="sub"><strong></strong><button id="close">关闭 ×</button></div><div id="zoom"></div></dialog>
<script>{_SCRIPT}</script></body></html>"""


_SCRIPT = """
const dialog = document.querySelector("dialog");
document.querySelectorAll(".preview").forEach(button => {
  button.addEventListener("click", () => {
    document.querySelector("#zoom").replaceChildren(...[...button.children].map(el => el.cloneNode(true)));
    dialog.querySelector("strong").textContent = button.querySelector("img").alt;
    dialog.showModal();
  });
});
document.querySelector("#close").onclick = () => dialog.close();
document.querySelector("#print").onclick = () => window.print();
"""

_STYLE = """
:root{--ink:#16282f;--muted:#516770;--rule:#dce5e6;--teal:#006c62;--bg:#f0f5f5}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.66 system-ui,'Microsoft YaHei',sans-serif;font-variant-numeric:tabular-nums;overflow-wrap:anywhere}
main{max-width:1350px;margin:auto;padding:26px}
header,section,nav{border:1px solid var(--rule);background:white;border-radius:15px;margin:0 0 18px;padding:26px 32px;scroll-margin-top:110px}
header{border-top:5px solid var(--teal)}
.sub,nav,.tools,.jump{display:flex;flex-wrap:wrap;align-items:center;gap:9px}
.sub,nav{justify-content:space-between}
.sub{font-size:13px;color:var(--muted)}.sub strong{color:var(--teal);font-size:16px}
h1,h2,h3,p,ul{margin:0 0 12px}h1,h2,h3{line-height:1.32}
h1{font-size:clamp(24px,3.25vw,42px);margin-top:20px}h2{font-size:24px;margin-top:10px}h3{font-size:16px}
.lead{font-size:19px;font-weight:600}p,.hint,small{color:var(--muted)}
small{display:block;font-size:12px;font-weight:400}
.cards,.columns,.gallery{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px}
.cards{margin:20px 0 13px}.cards>div{padding:14px 18px;border-radius:10px;background:#edf6f4}
.cards b{display:block;font-size:22px;color:#005c55}.cards span,.notice,.hint{font-size:13px}
.notice{margin:0;color:#88511b}
nav{position:sticky;top:6px;z-index:5;padding:11px 20px;box-shadow:0 4px 14px #1020200a}
.jump{flex:1;gap:5px}.jump a,.family a,.matrix a{border-radius:5px;background:#eff6f4;padding:4px 8px;display:inline-block;margin:1px 0}
a,button{color:var(--teal);font-size:14px;font-weight:600;cursor:pointer;text-decoration:none}
a:hover{background:#d3ebe5}button{background:none;border:0;padding:0}.tools{gap:15px;font-size:13px}label,input,summary{cursor:pointer}input{accent-color:var(--teal)}
.columns{margin:22px 0;gap:24px}article{border-top:3px solid var(--teal);padding-top:12px;font-size:14px}
article:nth-child(2){border-color:#c78c4e}article:nth-child(3){border-color:#4c759c}ul{padding-left:1.2em}li+li{margin-top:7px}
.scroll{overflow-x:auto}
.matrix{table-layout:fixed}.matrix td,.matrix th{vertical-align:middle;padding:6px 10px;white-space:nowrap;text-align:center}.matrix th:first-child{text-align:left}.matrix td{font-weight:600;border-left:2px solid white}
table{width:100%;border-collapse:collapse;text-align:left;font-size:14px}
th,td{padding:10px;border-bottom:1px solid var(--rule);vertical-align:top}thead{color:#44616a;background:#f1f5f6}
.family{min-width:520px}.family th:first-child{width:16%}.family td:nth-child(2){width:23%}
.gallery{grid-template-columns:repeat(auto-fit,minmax(min(160px,100%),1fr));gap:12px;margin:20px 0 10px}
figure{margin:0}figure small{margin:2px 0 6px}
.preview,#zoom{position:relative;display:block;overflow:hidden;line-height:0;border-radius:8px;width:100%}
.preview{cursor:zoom-in}img{display:block;max-width:100%;height:auto}.preview img{width:100%}
.absent{padding:55px 0;background:var(--bg);text-align:center;margin-top:28px}
figcaption{font-size:12px;line-height:1.5;padding-top:6px;color:#33505a}
i{position:absolute;pointer-events:none;border:1.5px solid #77ffeb;color:white;font:600 11px/1.2 system-ui;text-align:left;text-shadow:1px 1px 3px #000,0 0 2px #000}
.part{border:1px dashed #ffdb69}body:has(#part:not(:checked)) .part,body:has(#face:not(:checked)) .face{display:none}
.points{display:grid;grid-template-columns:auto 1fr;gap:10px 20px;background:#f0f7f6;border-radius:9px;padding:18px;margin:16px 0}.points strong,.human strong{color:var(--teal)}
.human{padding:12px 15px;border-left:3px solid #c78c4e;background:#fff8ec;margin:12px 0}.note{white-space:pre-wrap}
summary{font-weight:600;padding:15px 0}details{border-top:1px solid var(--rule);margin-top:8px}
.dim{min-width:790px;table-layout:fixed}.dim th:first-child{width:19%}.dim th:nth-child(3){width:31%}
.regions{font-size:12px;white-space:nowrap}.regions th:first-child{min-width:136px}.regions th,.regions td{padding:7px 9px}.regions .source{color:var(--teal);background:#eaf4f3;white-space:normal}
.rev{margin-top:12px}dialog{padding:14px;border:none;border-radius:12px;max-height:96vh;max-width:96vw}dialog::backdrop{background:#09151ddd}dialog .sub{margin:0 0 12px}#zoom{width:fit-content;margin:auto}#zoom img{max-height:80vh;max-width:90vw}
@media(max-width:820px){main{padding:9px}header,section,nav{padding:15px;scroll-margin-top:12px}.columns,.cards{grid-template-columns:1fr;gap:10px}.gallery{grid-template-columns:repeat(2,minmax(0,1fr))}.points{font-size:14px;padding:12px;gap:8px 10px}nav{position:static}.jump{flex-basis:100%}.cards b{font-size:19px}.lead{font-size:16px}}
@page{size:A4 landscape;margin:10mm}
@media print{nav,dialog,.sub a{display:none}body{font-size:10pt;background:white}main,section,header{padding:0;border:none}.scene,.scene details[open],.summary,#method{break-before:page}summary,h2{break-after:avoid}.matrix{min-width:0!important;print-color-adjust:exact}.matrix td,.matrix th{white-space:normal}details:not([open]){display:none}figure,tr,.points,.cards{break-inside:avoid}.gallery{grid-template-columns:repeat(6,minmax(0,1fr))}.columns,.cards{grid-template-columns:repeat(3,minmax(0,1fr))}.scroll{overflow:visible}table,.dim,.family,.regions{font-size:8pt;min-width:0;white-space:normal}.regions th,.regions td,td,th{padding:4px}.regions th:first-child{min-width:0}.regions small{font-size:7pt}}
"""
