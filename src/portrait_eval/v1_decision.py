"""Product checklist and comparison of rendered outputs, independent of votes.

Adapted from the October strategy/evidence pipeline (7a9f6b0). Keep unknowns,
incomparable groups and within-family counterexamples. Here the proposition is
a paired, same-person Y difference, not a device-vs-population score. Never
reuse the old thresholds for encoded Y' on linear Y.
"""

from __future__ import annotations

import re
from collections import defaultdict
from statistics import mean
from typing import Any

Row = dict[str, Any]
NAMES = (
    "人脸曝光与可读性",
    "肤色及整体色彩",
    "影调与立体感",
    "人脸与背景平衡",
    "细节、噪声与质感",
    "距离与多人清晰度",
    "美颜与五官保真",
    "透视与构图",
    "伪影、反光与分离",
    "风格与分享适用性",
)


def _targets(slot: Row) -> dict[str, Row]:
    """A detection-local index, even if identical on two frames, is not an ID."""
    if slot.get("kind") in {"missing", "dng_preview"} or slot.get("origin") == "detected":
        return {}
    return {
        f["id"]: f
        for f in slot.get("faces", [])
        if re.fullmatch(r"P[1-9][0-9]*", f["id"]) and f.get("origin") != "detected"
    }


def _dimension(index: int, state: str, finding: str, evidence: str, action: str) -> Row:
    return {
        "id": f"d{index:02}",
        "name": NAMES[index - 1],
        "state": state,
        "finding": finding,
        "evidence": evidence,
        "action": action,
    }


def _unpaired(reason: str, action: str, evidence: str) -> Row:
    return {
        "summary": reason,
        "tradeoff": "可单图查阅各区域，缺少同一人物的有效对照。",
        "action": action,
        "comparability": reason,
        "dimensions": [
            _dimension(i, "insufficient", reason, evidence, action) for i in range(1, 11)
        ],
    }


def _whole_only(left: Row, right: Row) -> Row:
    """Keep full-frame diagnostics when no person correspondence is available."""
    g, h = left["whole"], right["whole"]
    result = _unpaired(
        "主对照尚无共同人物编号",
        "核对取景和候选框。同一人物可标为相同 P 编号后重新比较。",
        "按单图展示，未推断人物对应关系。",
    )
    result["summary"] = (
        f"{left['device']} 全图 Y {g['y']:.4f}，{right['device']} 全图 Y {h['y']:.4f}。"
        "仅汇报单图测量。"
    )
    result["tradeoff"] = "全图亮度受取景和背景影响，无法代表同一人脸的变化。"
    dims = result["dimensions"]
    dims[1] = _dimension(
        2,
        "measured",
        "全图 HSV 饱和度",
        f"{left['device']} {g['sat']:.1%}，{right['device']} {h['sat']:.1%}",
        "复核整体彩度。未测同一人物的脸颊色差。",
    )
    if all("p90" in w and "p10" in w for w in (g, h)):
        dims[2] = _dimension(
            3,
            "measured",
            "全图编码亮度 Y′ 的 P90−P10",
            f"{left['device']} {g['p90'] - g['p10']:.3f}，{right['device']} {h['p90'] - h['p10']:.3f}",
            "检查亮部和阴影间的层次，脸部立体感待单独复核。",
        )
    dims[8] = _dimension(
        9,
        "review",
        "全图近白 / 近黑像素占比",
        f"{left['device']} {g['clip']:.2%} / {g['shadow']:.2%}，{right['device']} {h['clip']:.2%} / {h['shadow']:.2%}",
        "在强反光和暗部边缘复核纹理、光晕和分离伪影。",
    )
    return result


def _color(x: Row, y: Row) -> str:
    # Only common, explicitly marked cheeks. Never substitute whole-face color.
    parts = [x["part_metrics"], y["part_metrics"]]
    common = [k for k in ("left_cheek", "right_cheek") if all(k in p for p in parts)]
    if not common:
        return ""
    label = "双颊均值" if len(common) == 2 else ("左颊" if common[0] == "left_cheek" else "右颊")
    a, b = (
        mean(parts[1][k][channel] - parts[0][k][channel] for k in common) for channel in ("a", "b")
    )
    return f"{label} Δa* {a:+.1f}，Δb* {b:+.1f}"


def _shape(face: Row, slot: Row) -> str:
    x, y, w, h = face["bbox"]
    width, height = slot["width"], slot["height"]
    return f"高 {h / height:.1%}，中心 ({(x + w / 2) / width:.0%}, {(y + h / 2) / height:.0%})"


def _pair(left: Row, right: Row, people: list[str]) -> Row:
    a, b = left["device"], right["device"]
    if any(s.get("kind") == "missing" for s in (left, right)):
        return _unpaired("主对照缺图", "核对场景及文件对应，缺图保留空位。", f"{a} 与 {b}")
    g, h = left["whole"], right["whole"]
    global_y = f"全图 Y {g['y']:.4f} → {h['y']:.4f}"
    if any(s.get("kind") == "dng_preview" for s in (left, right)):
        return _unpaired("DNG 内嵌预览单列", "补同次拍摄的成片后再做机型对照。", global_y)
    if not people:
        return _whole_only(left, right)

    lx, rx = _targets(left), _targets(right)
    delta = h["y"] - g["y"]
    differences = {p: rx[p]["metrics"]["y"] - lx[p]["metrics"]["y"] for p in people}
    focus = max(people, key=lambda p: abs(differences[p]))
    shift = differences[focus]
    summary = f"{b} 相对 {a}，{focus} 脸框 ΔY {shift:+.4f}，全图 ΔY {delta:+.4f}。"
    if min(differences.values()) < 0 < max(differences.values()):
        tradeoff = "不同人物的亮度差方向相反，统一改变全图亮度可能顾此失彼。"
        action = "分别检查各人脸的测光权重、局部提亮与周边过渡。"
    elif shift * delta < 0:
        tradeoff = "全图与脸框的亮度差方向相反，只看全图会掩盖人脸变化。"
        action = "先对齐取景和脸框，再检查人脸区域与背景是否需要分别调节。"
    elif len(people) > 1:
        spread = max(differences.values()) - min(differences.values())
        tradeoff = f"各人脸 ΔY 的极差为 {spread:.4f}，需逐人检查，避免平均值掩盖差异。"
        action = "分人复看眼部和脸颊，检查多人测光、焦平面与运动差异。"
    else:
        tradeoff = (
            f"全图近白占比 {g['clip']:.2%} → {h['clip']:.2%}。人脸可读性与亮部纹理需分别复核。"
        )
        action = "固定取景与曝光做局部影调 A/B，同时观察眼窝、额头高光和脸周过渡。"

    # Build the visible evidence for every paired person. Each item is linked
    # to the person id used for native crops and the scene's geometry revision.
    rows: dict[str, list[str]] = defaultdict(list)
    for p in people:
        x, y = lx[p], rx[p]
        u, v = x["metrics"], y["metrics"]
        rows["y"].append(f"{p} {u['y']:.4f} → {v['y']:.4f} ({differences[p]:+.4f})")
        rows["color"].append(f"{p} {_color(x, y) or '无同侧脸颊框'}")
        rows["tone"].append(f"{p} {u['p90'] - u['p10']:.3f} → {v['p90'] - v['p10']:.3f}")
        if left["background"] and right["background"]:
            gap0 = u["y"] - left["background"]["y"]
            gap1 = v["y"] - right["background"]["y"]
            rows["balance"].append(f"{p} {gap0:+.4f} → {gap1:+.4f}")
        rows["detail"].append(
            f"{p} {u['detail']:.1f} → {v['detail']:.1f}，高通 σ {u['noise']:.2f} → {v['noise']:.2f}"
        )
        eyes = [f["part_metrics"].get("eyes") for f in (x, y)]
        if all(eyes):
            rows["eyes"].append(f"{p} 眼部 {eyes[0]['detail']:.1f} → {eyes[1]['detail']:.1f}")
        rows["shape"].append(f"{p} {_shape(x, left)} → {_shape(y, right)}")

    mixed_orientation = (left["width"] > left["height"]) != (right["width"] > right["height"])
    data = {key: " · ".join(values) for key, values in rows.items()}
    multi = len(people) > 1
    has_other_faces = max(len(left["faces"]), len(right["faces"])) > 1
    pair = f"{a} → {b}"
    paired = f"{pair}，按同场景共同编号 {'、'.join(people)} 比较成片，未校正姿态和取景。"
    if mixed_orientation:
        paired += "画幅方向不一致，先核对旋转和镜像，勿直接比较框高。"
    if any(len(s["faces"]) > len(people) for s in (left, right)):
        paired += "未配对人脸单列。"
    dimensions = [
        _dimension(1, "measured", f"{pair} 的脸框线性 Y 均值", data["y"], action),
        _dimension(
            2,
            "measured",
            f"全图 HSV 饱和度 {g['sat']:.1%} → {h['sat']:.1%}",
            data["color"],
            "左右颊按画面标注，注意镜像。同光照下复核脸颊、颈部与中性物。色差方向不代表肤色准确度。",
        ),
        _dimension(
            3,
            "measured",
            "脸框内编码亮度 Y′ 的 P90−P10",
            data["tone"],
            "对照额头与眼窝过渡，区分光照变化和局部压缩。",
        ),
        _dimension(
            4,
            "measured" if "balance" in data else "insufficient",
            "脸框 Y 减去背景 Y",
            data.get("balance", "扩展脸框外无可比较背景。"),
            "检查取景和亮背景占比，再看脸周是否出现光晕。",
        ),
        _dimension(
            5,
            "measured",
            "原尺寸脸框的拉普拉斯方差与高通残差",
            data["detail"],
            "对齐脸部尺度后检查睫毛、发丝及平坦皮肤。两个数值均受纹理、锐化和噪声影响。",
        ),
        _dimension(
            6,
            ("review" if multi else ("insufficient" if has_other_faces else "not_applicable")),
            "多人眼部清晰度需逐人确认" if multi else "共同人物不足两人",
            data.get("eyes", "无成对眼部框。") if multi else "、".join(people),
            "眼部数值为拉普拉斯方差。逐人核实距离、运动与焦点位置。"
            if multi
            else "多人对照需要两个共同编号。",
        ),
        _dimension(
            7,
            "review",
            "美颜强度与五官形变待核对",
            f"{pair} · {'、'.join(people)} 原尺寸裁片",
            "同时查看眼周纹理、皮肤及轮廓。判断保真度需同姿态无美颜参照。",
        ),
        _dimension(
            8,
            "review" if mixed_orientation else "measured",
            "横竖画幅不一致，先核对旋转与镜像"
            if mixed_orientation
            else "脸框相对画幅的高度与中心坐标",
            data["shape"],
            "先核对视场角与拍摄距离，再复核边缘人脸形变。",
        ),
        _dimension(
            9,
            "review",
            "全图极端亮度像素占比仅供定位",
            f"Y′ ≥ 0.98 占 {g['clip']:.2%} → {h['clip']:.2%}，Y′ ≤ 0.02 占 {g['shadow']:.2%} → {h['shadow']:.2%}",
            "放大复核发丝边界、镜片反光、鬼影与背景分离，近白不代表高光已丢失。",
        ),
        _dimension(
            10,
            "review",
            "分享偏好需要目标用户判断",
            f"{pair} · 全图",
            "在相同显示亮度和分享尺寸下匿名查看，记录偏好与代价。",
        ),
    ]
    return {
        "summary": summary,
        "tradeoff": tradeoff,
        "action": action,
        "comparability": paired,
        "dimensions": dimensions,
    }


def _analyze_scene(scene: Row, devices: list[str]) -> None:
    slots = {s["device"]: s for s in scene["slots"]}
    anchor = slots.get(devices[0], {"device": devices[0], "kind": "missing"})
    targets = _targets(anchor)
    comparisons = []
    if len(devices) == 1:
        scene["analysis"] = _unpaired("单设备测量", "补充第二台设备后比较。", devices[0])
    for device in devices[1:]:
        other = slots.get(device, {"device": device, "kind": "missing"})
        matched = _targets(other)
        people = sorted(targets.keys() & matched.keys(), key=lambda p: int(p[1:]))
        if device == devices[1]:
            scene["analysis"] = _pair(anchor, other, people)
        for p in people:
            comparisons.append(
                {
                    "left": devices[0],
                    "right": device,
                    "person": p,
                    "delta_y": matched[p]["metrics"]["y"] - targets[p]["metrics"]["y"],
                }
            )
    scene["analysis"]["comparisons"] = comparisons


def analyze(run: Row) -> None:
    """Update machine findings only. Observed signed values are not preferences."""
    devices = run["devices"]
    reference = devices[0]
    families: dict[str, list[Row]] = defaultdict(list)
    per_device: dict[str, list[tuple[str, str, float]]] = defaultdict(list)
    counters: list[str] = []
    for scene in run["scenes"]:
        _analyze_scene(scene, devices)
        families[scene["family"]].append(scene)
        slots = {s["device"]: s for s in scene["slots"]}
        for item in scene["analysis"]["comparisons"]:
            device, delta, person = item["right"], item["delta_y"], item["person"]
            per_device[device].append((scene["id"], person, delta))
            if device == devices[1]:
                global_delta = slots[device]["whole"]["y"] - slots[reference]["whole"]["y"]
                if global_delta * delta < 0:
                    counters.append(
                        f"{scene['id']} {device} 相对 {reference}，全图 ΔY {global_delta:+.4f}，{person} 脸框 ΔY {delta:+.4f}。"
                    )

    findings = []
    if not per_device:
        for device in devices:
            measured = [
                (s["id"], slot["whole"]["y"])
                for s in run["scenes"]
                for slot in s["slots"]
                if slot["device"] == device and slot["kind"] not in {"missing", "dng_preview"}
            ]
            if measured:
                low = min(measured, key=lambda v: v[1])
                high = max(measured, key=lambda v: v[1])
                findings.append(
                    f"{device} 共 {len(measured)} 张成片，全图 Y 范围 {low[1]:.4f}（{low[0]}）至 {high[1]:.4f}（{high[0]}）。"
                )
    for device in devices[1:]:
        values = per_device[device]
        if not values:
            if any(per_device.values()):
                findings.append(f"{device} 与 {reference} 暂无共同人物对照。")
            continue
        higher = sum(v > 0 for _, _, v in values)
        lower = sum(v < 0 for _, _, v in values)
        peak = max(values, key=lambda t: abs(t[2]))
        n = len({sid for sid, _, _ in values})
        findings.append(
            f"{device} 相对 {reference} 有 {n} 组、{len(values)} 对脸框，Y 较高 {higher} 对、较低 {lower} 对、相等 {len(values) - higher - lower} 对。"
            f"绝对差最大的为 {peak[0]} {peak[1]}，ΔY {peak[2]:+.4f}。"
        )

    groups = []
    for name, scenes in families.items():
        outcomes = []
        signs = set()
        for scene in scenes:
            pairs = [c for c in scene["analysis"]["comparisons"] if c["right"] == devices[1]]
            for c in pairs:
                d = c["delta_y"]
                if d:
                    signs.add(d > 0)
            label = "、".join(f"{c['person']} {c['delta_y']:+.4f}" for c in pairs)
            outcomes.append(f"{scene['id']} {label or '无有效主对照'}")
        evidence = " · ".join(outcomes)
        groups.append({"family": name, "scenes": [s["id"] for s in scenes], "finding": evidence})
        if len(signs) > 1:
            counters.append(f"{name} 内脸框 ΔY 方向不一致。{evidence}")

    n_scenes = len(run["scenes"])
    if len(devices) > 1:
        valid = len({sid for sid, _, _ in per_device[devices[1]]})
        headline = f"{devices[1]} 相对 {reference} 有 {valid}/{n_scenes} 组可按人物对照。场景族列出逐人脸框 ΔY，仅统计差值方向。"
        if not valid:
            headline = f"{devices[1]} 相对 {reference} 有 0/{n_scenes} 组可按人物对照。主对照仅展示单图测量。"
    else:
        headline = f"{reference} 单设备，共 {n_scenes} 组。"
    run["summary"] = {
        "headline": headline,
        "findings": findings,
        "counterexamples": counters,
        "families": groups,
        "actions": [
            "先复核差异最大样张的取景、姿态和人物对应。缺图、DNG 预览和未配对人脸均不进入趋势。",
            "对照脸框与全图的亮度方向，分别试验全局曝光和局部影调，同时复查肤色、亮部纹理与多人一致性。",
        ]
        if any(per_device.values())
        else ["查看各图的亮度分布和近白、近黑区域。需要逐人比较时，先核对场景和人物编号。"],
    }
