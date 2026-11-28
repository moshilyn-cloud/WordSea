"""Validate the LoCoMo source, organized memory library and drawing records."""

from collections import Counter
from copy import deepcopy
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import re

from wordsea.dimensions import DIMENSIONS
from wordsea.organization import apply_memberships


ROOT = Path(__file__).resolve().parent
EXPECTED_HASHES = {
    "organized_v2/neighbors.json": "e67f25189bef9020e2253f6b277cd9bf988943f6b70ac50724260dfe89a38d52",
    "retrieval_memories.json": "2c31fca468fb05926b66b6610f3d50ebcfa6029e39751679a2ffe28452528984",
    "organized_v2/retrieval_memories.json": "04c0c9c73d17b7bbbed6f3208ebc7715e6b19e1b6232175a0e336065075a9896",
    "organized_v2/organization_plan.json": "90a10561b6c5652edc2f88fdd94d191dc810e31acdbe9ed145d478a15b3bdae3",
    "organized_v2/PREVIEW.zh-CN.md": "cd5c008cb1fa83a6c27789d2486d1ee06c91d6d05afef2420b55d1632b518c3c",
}
MIN_NODE_IMPRESSION_DEPTH = 0.8


def tuned_records(records, plan, adjustments):
    """Apply the current node settings to the verified historical library."""
    tuned = deepcopy(records)
    by_id = {record["id"]: record for record in tuned}
    node_ids = {spec["id"] for spec in plan["nodes"]}
    for record_id, dimensions in adjustments["node_impression_depths"].items():
        if record_id not in node_ids:
            raise ValueError(f"Invalid node I adjustment for {record_id}")
        values = by_id[record_id]["维度"]
        for dimension, depth in dimensions.items():
            if dimension not in values:
                raise ValueError(f"Invalid node I adjustment for {record_id} in {dimension}")
            if type(depth) not in (int, float) or not 0 <= depth <= 1:
                raise ValueError(f"Invalid node I for {record_id} in {dimension}")
            values[dimension]["I"] = depth

    eligible_dimensions = {}
    for node_id in node_ids:
        eligible = {name for name, values in by_id[node_id]["维度"].items()
                    if values["I"] > MIN_NODE_IMPRESSION_DEPTH}
        if not eligible:
            raise ValueError(f"{node_id} needs at least one dimension with I above {MIN_NODE_IMPRESSION_DEPTH}")
        eligible_dimensions[node_id] = eligible

    decisions = deepcopy(plan["decisions"])
    for link in adjustments["excluded_memberships"]:
        decisions[link["member"]][link["dimension"]].remove(link["node"])
    checked = apply_memberships(tuned, eligible_dimensions, decisions, goodness_bounds=(0, 1))
    for record, verified in zip(tuned, checked):
        retained_links = set(verified["归属"])
        record["归属"] = [link for link in record["归属"] if link in retained_links]
    return tuned


def validate_image_records(records, image_records):
    if [record["id"] for record in image_records] != [record["id"] for record in records]:
        raise ValueError("Drawing record IDs or order differ from the organized library")

    added_fields = {"简单描述", "颜色", "大小", "透明度", "位置", "上次强化时间", "可回忆度", "半衰期"}
    for original, image_record in zip(records, image_records):
        record_id = original["id"]
        inherited = {field: value for field, value in original.items() if field != "来源"}
        if image_record.keys() != inherited.keys() | added_fields:
            raise ValueError(f"Unexpected drawing fields for {record_id}")
        if any(image_record[field] != value for field, value in inherited.items()):
            raise ValueError(f"Inherited fields changed for {record_id}")

        description = image_record["简单描述"]
        if not isinstance(description, str) or not 1 <= len(description) <= 10:
            raise ValueError(f"Invalid description length for {record_id}")
        if description != description.strip() or len(description.splitlines()) != 1:
            raise ValueError(f"Description must be a single trimmed line for {record_id}")
        color = image_record["颜色"]
        if not isinstance(color, str) or re.fullmatch(r"#[0-9A-Fa-f]{6}", color) is None:
            raise ValueError(f"Invalid drawing color for {record_id}")
        if image_record["透明度"] != 0.5:
            raise ValueError(f"Invalid transparency for {record_id}")

        size, positions = image_record["大小"], image_record["位置"]
        if not isinstance(positions, dict) or positions.keys() != set(DIMENSIONS):
            raise ValueError(f"Saved positions must have one slot per dimension for {record_id}")
        if any(box is not None for box in positions.values()):
            if type(size) is not int or size <= 0:
                raise ValueError(f"Saved text size must be a positive pixel integer for {record_id}")
        elif size is not None:
            raise ValueError(f"Saved text size requires a saved position for {record_id}")
        for dimension, box in positions.items():
            if box is None:
                continue
            label = f"{record_id} in {dimension}"
            if not isinstance(box, dict) or box.keys() != {"left", "top", "right", "bottom"}:
                raise ValueError(f"Saved position must be a text box for {label}")
            if any(type(edge) is not int or edge < 0 for edge in box.values()):
                raise ValueError(f"Saved text box coordinates must be nonnegative pixel integers for {label}")
            if box["left"] >= box["right"] or box["top"] >= box["bottom"]:
                raise ValueError(f"Saved text box must have positive width and height for {label}")

        try:
            last_reinforced = datetime.fromisoformat(image_record["上次强化时间"])
        except (TypeError, ValueError) as error:
            raise ValueError(f"Invalid reinforcement date for {record_id}") from error
        if last_reinforced.utcoffset() is None:
            raise ValueError(f"Missing reinforcement time zone for {record_id}")
        recall = image_record["可回忆度"]
        half_life = image_record["半衰期"]
        if type(recall) not in (int, float) or not 0 <= recall <= 1:
            raise ValueError(f"Invalid recall strength for {record_id}")
        if type(half_life) not in (int, float) or not 0 < half_life <= 90:
            raise ValueError(f"Invalid half-life in days for {record_id}")


def validate():
    files = {name: (ROOT / name).read_bytes() for name in EXPECTED_HASHES}
    for name, content in files.items():
        if sha256(content).hexdigest() != EXPECTED_HASHES[name]:
            raise ValueError(f"Historical file checksum mismatch for {name}")

    source = json.loads(files["retrieval_memories.json"])
    records = json.loads(files["organized_v2/retrieval_memories.json"])
    plan = json.loads(files["organized_v2/organization_plan.json"])
    original = {record["id"]: record for record in source}
    recorded = {record["id"]: record for record in records}
    if len(original) != len(source) or len(recorded) != len(records):
        raise ValueError("Duplicate memory ID")

    promoted = {spec["from"]: spec["id"] for spec in plan["nodes"] if spec["from"]}
    derived = {spec["id"] for spec in plan["nodes"] if not spec["from"]}
    if recorded.keys() != (original.keys() - promoted.keys()) | set(promoted.values()) | derived:
        raise ValueError("Restored IDs differ from the source and node plan")
    for original_id, record in original.items():
        record_id = promoted.get(original_id, original_id)
        restored = recorded[record_id]
        if restored != {**record, "id": record_id, "归属": restored["归属"]}:
            raise ValueError(f"Source fields changed for {original_id}")

    dimensions = {spec["id"]: spec["dimensions"] for spec in plan["nodes"]}
    checked = apply_memberships(records, dimensions, plan["decisions"], goodness_bounds=(0, 1))
    for record in checked:
        record_id = record["id"]
        if sorted(recorded[record_id]["归属"]) != record["归属"]:
            raise ValueError(f"Memberships differ from the reviewed plan for {record_id}")

    image_path = ROOT / "organized_v2/image_memories.json"
    adjustments = json.loads((ROOT / "organized_v2/node_i_adjustments.json").read_bytes())
    current = tuned_records(records, plan, adjustments)
    validate_image_records(current, json.loads(image_path.read_bytes()))

    ordinary = [record for record in records if record["id"].startswith("m")]
    counts = Counter(len(record["归属"]) for record in ordinary)
    print(f"PASS: {len(source)} source records, {len(records)} organized records, "
          f"{len(promoted)} promoted nodes, {len(derived)} derived nodes")
    print(f"{len(ordinary) - counts[0]} assigned, {counts[0]} unassigned, "
          f"{sum(count for links, count in counts.items() if links > 1)} multiply assigned, "
          f"{sum(links * count for links, count in counts.items())} memberships")
    current_memberships = sum(len(record["归属"]) for record in current if record["id"].startswith("m"))
    print(f"PASS: {len(current)} drawing records, {current_memberships} current memberships")


if __name__ == "__main__":
    validate()
