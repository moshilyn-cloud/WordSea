"""Freeze the formal A inputs and compare the two rendered memory graphs."""

import argparse
from collections import Counter
from hashlib import file_digest
import json
from math import sqrt
from pathlib import Path
import struct

from wordsea.inputs import read_json, validate_neighbors, validate_records
from wordsea.metrics import Box, background_clearance, coverage, measure_neighbors


ARTIFACTS = ("parameters.json", "layout.json", "memory_graph.png")
FIXED_PARAMETERS = (
    "input_kind", "font", "node_size_px", "text_size_px", "axis_size_px", "opacity",
    "overlap_limit", "axis_strength", "node_opacity", "node_gap_px", "gravity", "field_cost_weight",
    "memory_semantic_strength", "cosine_cutoff", "seed", "iterations_per_scale", "restarts",
    "compaction_factors", "quality_tolerance", "semantic_edges", "padding_px", "background",
)
OUTCOMES = ("wrong_closer", "tied", "assigned_closer")


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(data, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")


def load_run(directory):
    parameters = read_json(directory / "parameters.json")
    layout = read_json(directory / "layout.json")
    width, height = (layout["canvas_px"][key] for key in ("width", "height"))
    with (directory / "memory_graph.png").open("rb") as stream:
        header = stream.read(24)
    if header[:8] != b"\x89PNG\r\n\x1a\n" or struct.unpack_from(">II", header, 16) != (width, height):
        raise ValueError(f"{directory} 的 PNG 尺寸与坐标不符")
    return parameters, layout


def check_records(path, parameters, layout):
    if sha256(path) != parameters["inputs"]["records"]["sha256"]:
        raise ValueError(f"记录文件哈希与运行参数不符：{path}")
    records, memberships, _ = validate_records(read_json(path))
    if records != {key: position["record"] for key, position in layout["positions"].items()}:
        raise ValueError("坐标的记录或归属与原始输入不符")
    return records, memberships


def semantic_rows(layout, ids, parameters):
    rows = dict.fromkeys(ids, ())
    seen = set()
    for item in layout["metrics"]["neighbors_by_id"]:
        record_id = item["id"]
        if record_id not in rows or record_id in seen:
            raise ValueError(f"语义行存在重复或未知 ID：{record_id}")
        rows[record_id] = item["cosine_neighbors"]
        seen.add(record_id)
    validated = validate_neighbors({"neighbors": {key: list(value) for key, value in rows.items()}}, ids)
    directed = {(source, target): score for source, row in validated.items() for target, score in row}
    cutoff = parameters["cosine_cutoff"]
    if (len(directed) != 2 * parameters["semantic_edges"]
            or any(score <= cutoff or directed.get((target, source)) != score
                   for (source, target), score in directed.items())):
        raise ValueError("语义边数、阈值或双向余弦值不符合正式运行参数")
    return validated


def verify_baseline(parameters, layout, records, memberships):
    counts = Counter(len(record["归属"]) for key, record in records.items() if key.startswith("m"))
    if (parameters["input_kind"], parameters["gravity_field"], parameters["semantic_edges"],
            layout["canvas_px"], len(records), len(memberships), counts) != (
                "formal", "rectangle", 294, {"width": 930, "height": 500}, 85, 54, {0: 25, 1: 52, 2: 1}):
        raise ValueError("输入与 930 × 500 的正式基线 A 不符")


def freeze_neighbors(baseline, records_path, output):
    parameters, layout = load_run(baseline)
    records, memberships = check_records(records_path, parameters, layout)
    verify_baseline(parameters, layout, records, memberships)
    rows = semantic_rows(layout, records, parameters)
    frozen = {
        "baseline_artifacts_sha256": {name: sha256(baseline / name) for name in ARTIFACTS},
        "encoder": parameters["inputs"]["encoder"],
        "neighbors": {source: [{"id": target, "cosine": score} for target, score in row]
                      for source, row in rows.items()},
    }
    write_json(output, frozen)
    print(f"已冻结 {len(records)} 个 ID、{len(memberships)} 条归属、{parameters['semantic_edges']} 对语义边")


def verify_replay(baseline, replay):
    parameters_a, layout_a = load_run(baseline)
    parameters_replay, layout_replay = load_run(replay)
    for key in (*FIXED_PARAMETERS, "gravity_field", "search"):
        if parameters_a[key] != parameters_replay[key]:
            raise ValueError(f"A 复跑参数或搜索结果不一致：{key}")
    if layout_a != layout_replay or sha256(baseline / "memory_graph.png") != sha256(replay / "memory_graph.png"):
        raise ValueError("A 复跑的坐标、指标或 PNG 与正式产物不一致")
    print(f"A 复跑一致：{len(layout_a['positions'])} 个位置、完整布局指标与 PNG SHA-256")


def measure(layout, records, memberships, rows):
    ids = sorted(records)
    boxes = {key: Box(**layout["positions"][key]["text_box_px"]) for key in ids}
    nodes = [key for key in ids if key.startswith("n")]
    members = [key for key in ids if key.startswith("m")]
    assigned = {key: set() for key in members}
    for node, member in memberships:
        assigned[member].add(node)
    node_counts = {key: {"assigned": 0, "foreign": 0, "unassigned": 0} for key in nodes}
    inside_centers = {key: [] for key in nodes}
    observations = {key: [] for key in ("assigned", "foreign", "unassigned")}
    singles, shared = {}, {}
    for member in members:
        x, y = point = boxes[member].center
        if layout["positions"][member]["center_px"] != [x, y]:
            raise ValueError(f"条目中心与文字框不符：{member}")
        truth = assigned[member]
        distances = {}
        for node in nodes:
            box = boxes[node]
            dx, dy = box.nearest_offset_from(point)
            distances[node] = dx * dx + dy * dy
            if box.left <= x < box.right and box.top <= y < box.bottom:
                kind = "assigned" if node in truth else "foreign"
                node_counts[node][kind] += 1
                observations[kind].append({"member": member, "node": node})
                if kind == "assigned":
                    inside_centers[node].append(point)
                elif not truth:
                    node_counts[node]["unassigned"] += 1
                    observations["unassigned"].append({"member": member, "node": node})
        if len(truth) == 1:
            node, = truth
            correct = distances[node]
            wrong = min(value for key, value in distances.items() if key != node)
            outcome = "tied"
            if correct < wrong:
                outcome = "assigned_closer"
            elif wrong < correct:
                outcome = "wrong_closer"
            singles[member] = {
                "title": records[member]["简单描述"], "assigned": node,
                "nearest_wrong_nodes": [key for key in nodes if key != node and distances[key] == wrong],
                "assigned_distance_px": sqrt(correct), "wrong_distance_px": sqrt(wrong),
                "margin_px": sqrt(wrong) - sqrt(correct),
                "outcome": outcome,
            }
        elif len(truth) > 1:
            ranked = sorted(nodes, key=distances.__getitem__)
            shared[member] = []
            for node in ranked:
                distance = distances[node]
                entry = {"node": node, "title": records[node]["简单描述"], "assigned": node in truth,
                         "distance_px": sqrt(distance), "rank": 1 + sum(value < distance for value in distances.values())}
                if node in truth:
                    entry["wrong_nodes_ahead"] = [key for key in ranked if key not in truth and distances[key] < distance]
                    entry["wrong_nodes_tied"] = [key for key in ranked if key not in truth and distances[key] == distance]
                shared[member].append(entry)
    for node, centers in inside_centers.items():
        node_counts[node]["assigned_center_span_xy_px"] = [
            max(values) - min(values) for values in zip(*centers)
        ] if centers else [0, 0]

    indices = {key: index for index, key in enumerate(ids)}
    ordered_boxes = [boxes[key] for key in ids]
    foreground = [indices[key] for key in members]
    expected = [tuple(indices[target] for target, _ in rows[key]) for key in ids]
    recall, hits = measure_neighbors(ordered_boxes, expected)
    width, height = (layout["canvas_px"][key] for key in ("width", "height"))
    return {
        "single_counts": {value: sum(item["outcome"] == value for item in singles.values()) for value in OUTCOMES},
        "singles": singles, "shared": shared,
        "inside_counts": {kind: len(pairs) for kind, pairs in observations.items()},
        "inside_pairs": observations, "inside_by_node": node_counts,
        "costs": {"width_px": width, "height_px": height, "canvas_area_px2": width * height,
                  "cosine_neighbor_overlap": recall, "neighbor_matches": sum(hit for _, _, _, hit in hits),
                  "neighbor_comparisons": sum(map(len, expected)),
                  "minimum_background_gap_px": background_clearance(ordered_boxes, [indices[key] for key in nodes]),
                  "maximum_coverage_ratio": max(coverage(ordered_boxes, foreground)[0])},
    }


def compare(baseline, variant, records_path, output, neighbors_path=None):
    parameters_a, layout_a = load_run(baseline)
    parameters_b, layout_b = load_run(variant)
    for key in FIXED_PARAMETERS:
        if parameters_a[key] != parameters_b[key]:
            raise ValueError(f"A/B 固定参数不一致：{key}")
    if parameters_a["search"]["base_length_px"] != parameters_b["search"]["base_length_px"]:
        raise ValueError("A/B 初始语义距离尺度不一致")
    if parameters_b["gravity_field"] != "excess-recovery":
        raise ValueError("B 未使用超距恢复力")
    records, memberships = check_records(records_path, parameters_a, layout_a)
    check_records(records_path, parameters_b, layout_b)
    verify_baseline(parameters_a, layout_a, records, memberships)
    rows = semantic_rows(layout_a, records, parameters_a)
    frozen_path = neighbors_path if neighbors_path is not None else variant / "neighbors.json"
    frozen = read_json(frozen_path)
    if (sha256(frozen_path) != parameters_b["inputs"]["neighbors"]["sha256"]
            or frozen["baseline_artifacts_sha256"] != {name: sha256(baseline / name) for name in ARTIFACTS}
            or rows != validate_neighbors(frozen, records)
            or rows != semantic_rows(layout_b, records, parameters_b)):
        raise ValueError("A 产物已变动、B 输入哈希不符，或 A/B 的语义边和余弦值不一致")

    first = measure(layout_a, records, memberships, rows)
    second = measure(layout_b, records, memberships, rows)
    improved, regressed = [], []
    for key, before in first["singles"].items():
        after = second["singles"][key]
        change = OUTCOMES.index(after["outcome"]) - OUTCOMES.index(before["outcome"])
        if change:
            (improved if change > 0 else regressed).append({"id": key, "A": before, "B": after})
    write_json(output, {
        "comparability": {"records": len(records), "memberships": len(memberships),
                          "identical_semantic_edges": parameters_a["semantic_edges"],
                          "frozen_neighbors_sha256": sha256(frozen_path),
                          "baseline_artifacts_sha256": frozen["baseline_artifacts_sha256"],
                          "analysis_source_sha256": sha256(Path(__file__))},
        "A": first, "B": second, "single_improved": improved, "single_regressed": regressed,
        "cost_delta_B_minus_A": {key: value - first["costs"][key] for key, value in second["costs"].items()},
    })
    print(f"单归属 {first['single_counts']} → {second['single_counts']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, options in {"freeze-neighbors": ("records", "output"), "verify-replay": ("replay",),
                          "compare": ("variant", "records", "output")}.items():
        command = commands.add_parser(name)
        for option in ("baseline", *options):
            command.add_argument(f"--{option}", type=Path, required=True)
        if name == "compare":
            command.add_argument("--neighbors", type=Path, help="冻结近邻表路径，默认读取变体目录的 neighbors.json")
    args = parser.parse_args()
    if args.command == "freeze-neighbors":
        freeze_neighbors(args.baseline, args.records, args.output)
    elif args.command == "verify-replay":
        verify_replay(args.baseline, args.replay)
    else:
        compare(args.baseline, args.variant, args.records, args.output, args.neighbors)


if __name__ == "__main__":
    main()
