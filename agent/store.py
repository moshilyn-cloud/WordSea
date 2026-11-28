"""Local WordSea operations used by the OMP adapter."""

import argparse
import json
import os
import shutil
import sys
import tempfile
from contextlib import redirect_stdout
from datetime import UTC, datetime
from pathlib import Path
from time import sleep
from uuid import UUID, uuid4

from wordsea.__main__ import main as render_graph
from wordsea.dimensions import DIMENSIONS, NODE_DEPTH_THRESHOLD, TIME_DIMENSION, GOODNESS_DIMENSION, RELATION_DIMENSION
from wordsea.inputs import (RecordsConflict, bounded_number, json_bytes, parse_json, parse_timestamp, read_json,
                                 reinforce_memory, stage_records_write, validate_records)
from wordsea.layout import DEFAULT_COSINE_CUTOFF
from wordsea.neighbors import encode_neighbors
from wordsea.organization import apply_memberships


GRAPH_NAMES = dict(zip(DIMENSIONS, ("time", "goodness", "relationship"), strict=True))


def library(root, seed):
    root.mkdir(parents=True, exist_ok=True)
    path = root / "image_memories.json"
    if not path.exists():
        with tempfile.TemporaryDirectory(dir=root) as folder:
            staged = Path(folder) / path.name
            shutil.copyfile(seed, staged)
            try:
                if os.name == "nt":
                    staged.rename(path)
                else:
                    os.link(staged, path)
            except FileExistsError:
                pass
    return path


def add_memory(path, data):
    original = path.read_bytes()
    records, _, _ = validate_records(parse_json(original))
    memory_id = f"m{UUID(data['key']).hex}"
    if memory_id in records:
        existing = records[memory_id]
        if existing["记忆内容"] != data["text"].strip():
            raise ValueError("同一写入调用已保存了不同正文")
        return {"id": memory_id, "归属": existing["归属"]}
    dimensions = {}
    for dim, values in zip(DIMENSIONS, (data["time"], data["goodness"], data["relationship"]), strict=True):
        depth = bounded_number(values["depth"], 0, 1, f"{dim}的印象深度")
        if dim == TIME_DIMENSION:
            start = parse_timestamp(values["start"], "记忆起点")
            end = parse_timestamp(values["end"], "记忆终点")
            if end <= start:
                raise ValueError("记忆终点须晚于起点")
            dimensions[dim] = {"起点": start.isoformat(), "终点": end.isoformat(), "I": depth}
        else:
            dimensions[dim] = {"值": bounded_number(values["value"], 0, 1, dim), "I": depth}
    description = data["description"].strip()
    if len(description) > 10:
        raise ValueError("图上简述最多 10 个字符")
    record = {
        "id": memory_id, "记忆内容": data["text"].strip(), "简单描述": description, "颜色": data["color"],
        "维度": dimensions, "归属": [], "位置": dict.fromkeys(DIMENSIONS), "大小": None,
        "可回忆度": 1, "半衰期": 3.5, "上次强化时间": datetime.now(UTC).isoformat(),
    }
    selections = {dim: data.get("memberships", {}).get(name, []) for dim, name in GRAPH_NAMES.items()}
    selected_ids = set().union(*selections.values())
    if selected_ids:
        selected = [records[node] for node in sorted(selected_ids)]
        organizing_dimensions = {
            node["id"]: [dim for dim in DIMENSIONS
                         if node["维度"].get(dim, {}).get("I", 0) > NODE_DEPTH_THRESHOLD]
            for node in selected
        }
        links = apply_memberships([record, *selected], organizing_dimensions,
                                  {memory_id: selections}, goodness_bounds=(0, 1))
        record["归属"] = links[0]["归属"]
        for node_id in record["归属"]:
            records[node_id]["归属"].append(memory_id)
    records[memory_id] = record
    updated = list(records.values())
    validate_records(updated)
    with stage_records_write(path, original, json_bytes(updated)) as staged:
        staged.replace(path)
    return {"id": memory_id, "归属": record["归属"]}


def update_memory(path, data):
    original = path.read_bytes()
    records, _, _ = validate_records(parse_json(original))
    target_id = data.get("id")
    if not target_id or target_id not in records:
        raise ValueError(f"未找到目标记忆或母节点：{target_id}")
    record = records[target_id]
    is_node = target_id.startswith("n")

    if "text" in data and data["text"]:
        record["记忆内容"] = data["text"].strip()
    if "description" in data and data["description"]:
        desc = data["description"].strip()
        if len(desc) > 10:
            raise ValueError("图上简述最多 10 个字符")
        record["简单描述"] = desc
    if "color" in data and data["color"]:
        record["颜色"] = data["color"].strip()

    dim_inputs = {
        TIME_DIMENSION: data.get("time"),
        GOODNESS_DIMENSION: data.get("goodness"),
        RELATION_DIMENSION: data.get("relationship")
    }
    for dim, values in dim_inputs.items():
        if not values:
            continue
        if "depth" in values and values["depth"] is not None:
            record["维度"][dim]["I"] = bounded_number(values["depth"], 0, 1, f"{dim}的印象深度")
        if dim == TIME_DIMENSION:
            if "start" in values and values["start"]:
                start = parse_timestamp(values["start"], "记忆起点")
                record["维度"][dim]["起点"] = start.isoformat()
            if "end" in values and values["end"]:
                end = parse_timestamp(values["end"], "记忆终点")
                record["维度"][dim]["终点"] = end.isoformat()
            if parse_timestamp(record["维度"][dim]["终点"], "记忆终点") <= parse_timestamp(record["维度"][dim]["起点"], "记忆起点"):
                raise ValueError("记忆终点须晚于起点")
        else:
            if "value" in values and values["value"] is not None:
                record["维度"][dim]["值"] = bounded_number(values["value"], 0, 1, dim)

    if not is_node and "memberships" in data and data["memberships"] is not None:
        for old_parent in list(record.get("归属", [])):
            if old_parent in records and target_id in records[old_parent].get("归属", []):
                records[old_parent]["归属"].remove(target_id)
        record["归属"] = []

        selections = {dim: data["memberships"].get(name, []) for dim, name in GRAPH_NAMES.items()}
        selected_ids = set().union(*selections.values())
        if selected_ids:
            selected = [records[node] for node in sorted(selected_ids)]
            organizing_dimensions = {
                node["id"]: [dim for dim in DIMENSIONS
                             if node["维度"].get(dim, {}).get("I", 0) > NODE_DEPTH_THRESHOLD]
                for node in selected
            }
            links = apply_memberships([record, *selected], organizing_dimensions,
                                      {target_id: selections}, goodness_bounds=(0, 1))
            record["归属"] = links[0]["归属"]
            for node_id in record["归属"]:
                if target_id not in records[node_id]["归属"]:
                    records[node_id]["归属"].append(target_id)

    updated = list(records.values())
    validate_records(updated)
    with stage_records_write(path, original, json_bytes(updated)) as staged:
        staged.replace(path)
    return {"id": target_id, "简单描述": record["简单描述"], "维度": record["维度"], "归属": record.get("归属", []), "status": "updated"}


def recall_records(path, model, query_text=None, target_id=None):
    records, _, _ = validate_records(read_json(path))
    if target_id:
        if target_id not in records:
            raise ValueError(f"未找到目标记忆或母节点：{target_id}")
        r = records[target_id]
        return [{
            "id": r["id"],
            "简单描述": r["简单描述"],
            "记忆内容": r["记忆内容"],
            "颜色": r.get("颜色"),
            "维度": r["维度"],
            "归属": r.get("归属", []),
            "可回忆度": r.get("可回忆度"),
            "半衰期": r.get("半衰期")
        }]
    if not query_text:
        raise ValueError("召回时需要提供 target_id 或 query_text")
    probe_id = "m" + uuid4().hex
    neighbors, _ = encode_neighbors({probe_id: {"记忆内容": query_text}, **records}, model, -1, 2)
    results = []
    for rid, score in neighbors[probe_id][:6]:
        r = records[rid]
        results.append({
            "id": r["id"],
            "简单描述": r["简单描述"],
            "记忆内容": r["记忆内容"],
            "颜色": r.get("颜色"),
            "维度": r["维度"],
            "归属": r.get("归属", []),
            "相关度": round(score, 4)
        })
    return results


def candidate_nodes(path, model, text):
    records, _, _ = validate_records(read_json(path))
    nodes = {i: r for i, r in records.items() if i.startswith("n")}
    probe_id = "m" + uuid4().hex
    neighbors, _ = encode_neighbors({probe_id: {"记忆内容": text}, **nodes}, model, -1, 2)
    return [
        {"id": i, "简述": nodes[i]["简单描述"],
         "维度": [GRAPH_NAMES[d] for d in DIMENSIONS
                  if nodes[i]["维度"].get(d, {}).get("I", 0) > NODE_DEPTH_THRESHOLD]}
        for i, _ in neighbors[probe_id][:5]
    ]


def render(path, root, model):
    revision = uuid4().hex
    output = root / "graphs" / revision
    output.mkdir(parents=True)
    try:
        sys.argv = ["wordsea", "--records", str(path), "--model", str(model), "--output", str(output),
                    "--cosine-cutoff", str(DEFAULT_COSINE_CUTOFF), "--input-kind", "formal", "--threads", "2",
                    "--time-origin", datetime.now(UTC).isoformat()]
        with redirect_stdout(sys.stderr):
            render_graph()
    except BaseException:
        shutil.rmtree(output)
        raise
    return {"revision": revision}


def reinforce(path, root, data):
    revision = UUID(data["revision"]).hex
    stem = data["dimension"]
    if stem not in GRAPH_NAMES.values():
        raise ValueError("未知的记忆图维度")
    layout = read_json(root / "graphs" / revision / f"{stem}.layout.json")
    width, height = (layout["canvas_px"][key] for key in ("width", "height"))
    x1, y1, x2, y2 = (bounded_number(v, 0, 1000, "图像坐标") for v in data["box"])
    if x1 >= x2 or y1 >= y2:
        raise ValueError("矩形需要正宽和正高")
    left, top, right, bottom = x1 * width / 1000, y1 * height / 1000, x2 * width / 1000, y2 * height / 1000
    area = (right - left) * (bottom - top)
    scores = []
    for memory_id, entry in layout["positions"].items():
        box = entry["text_box_px"]
        l, t, r, b = (box[key] for key in ("left", "top", "right", "bottom"))
        intersection = max(0, min(right, r) - max(left, l)) * max(0, min(bottom, b) - max(top, t))
        if intersection:
            scores.append((intersection / (area + (r - l) * (b - t) - intersection), memory_id))
    scores.sort(reverse=True)
    if not scores or (len(scores) > 1 and scores[0][0] == scores[1][0]):
        raise ValueError("该范围未能明确对应记忆，请缩小或调整矩形")
    memory_id = scores[0][1]
    states = reinforce_memory(path, memory_id, at=datetime.now(UTC))
    return {"id": memory_id, "可回忆度": states[memory_id].initial_recall,
            "半衰期": states[memory_id].half_life_days, "已强化": list(states)}


def mutate(path, root, operation, data):
    for attempt in range(6):
        try:
            if operation == "write":
                return add_memory(path, data)
            elif operation == "update":
                return update_memory(path, data)
            return reinforce(path, root, data)
        except RecordsConflict:
            if attempt == 5:
                raise
            sleep(0.025 * (attempt + 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("render", "candidates", "write", "reinforce", "recall", "update"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--seed", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    try:
        path = library(root, args.seed)
        data = json.load(sys.stdin)
        if args.operation == "render":
            result = render(path, root, args.model)
        elif args.operation == "candidates":
            result = candidate_nodes(path, args.model, data["text"])
        elif args.operation == "recall":
            result = recall_records(path, args.model, data.get("query_text"), data.get("target_id"))
        else:
            result = mutate(path, root, args.operation, data)
        print(json.dumps(result, ensure_ascii=False))
    except (KeyError, OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"WordSea：{error}\n")


if __name__ == "__main__":
    main()
