"""Read and update drawing records, and read sparse cosine neighborhoods."""

import json
import math
import re
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from .forgetting import MAX_HALF_LIFE_DAYS, RecallState


RECALL_FIELDS = ("上次强化时间", "可回忆度", "半衰期")


class RecordsConflict(RuntimeError):
    """The library changed or is being committed by another writer."""


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"JSON 字段重复：{key}")
        result[key] = value
    return result


def read_json(path):
    return parse_json(path.read_bytes())


def parse_json(content):
    return json.loads(content.decode("utf-8-sig"), object_pairs_hook=_unique_object)


def json_bytes(data):
    return (json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode("utf-8")


@contextmanager
def stage_records_write(path, original, updated):
    """Stage an atomic replacement while excluding other memory library writers."""
    pending = path.with_name(f".{path.name}.rendering")
    try:
        pending.mkdir()
    except FileExistsError as error:
        raise RecordsConflict(f"记忆库正在回写：{pending}") from error
    staged = pending / "records.json"
    try:
        if path.read_bytes() != original:
            raise RecordsConflict("记忆库在读取后已修改，请重新读取")
        staged.write_bytes(updated)
        yield staged
    finally:
        staged.unlink(missing_ok=True)
        pending.rmdir()


def bounded_number(value, low, high, description):
    if type(value) not in (int, float) or not low <= value <= high or not math.isfinite(value):
        raise ValueError(f"{description}必须是 [{low}, {high}] 内的有限数值")
    return float(value)


def parse_timestamp(value, description):
    try:
        timestamp = datetime.fromisoformat(value)
        if timestamp.utcoffset() is not None:
            return timestamp.astimezone(UTC)
    except (TypeError, ValueError, OverflowError):
        pass
    raise ValueError(f"{description}必须是带时区的 ISO 时间")


def read_recall_state(record):
    missing = [field for field in RECALL_FIELDS if field not in record]
    if len(missing) == len(RECALL_FIELDS):
        return None
    record_id = record["id"]
    if missing:
        raise ValueError(f"{record_id} 缺少遗忘状态字段：{'、'.join(missing)}")
    last_reinforced = parse_timestamp(record["上次强化时间"], f"{record_id} 的上次强化时间")
    recall = bounded_number(record["可回忆度"], 0, 1, f"{record_id} 的可回忆度")
    half_life = bounded_number(record["半衰期"], 0, MAX_HALF_LIFE_DAYS, f"{record_id} 的半衰期（天）")
    if half_life == 0:
        raise ValueError(f"{record_id} 的半衰期必须大于 0 天")
    return RecallState(last_reinforced, recall, half_life)


def validate_records(data):
    if not isinstance(data, list) or not data:
        raise ValueError("绘图记录需要非空 JSON 数组")
    records = {}
    relationships = {}
    for record in data:
        record_id = record.get("id") if isinstance(record, dict) else None
        if not isinstance(record_id, str) or not re.fullmatch(r"[nm]\S+", record_id):
            raise ValueError(f"记录 ID 必须以 n 或 m 开头：{record_id!r}")
        if record_id in records:
            raise ValueError(f"记录 ID 重复：{record_id}")
        for field in ("记忆内容", "简单描述"):
            value = record.get(field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{record_id} 的{field}需要非空文本")
        if any(ord(char) < 32 for char in record["简单描述"]):
            raise ValueError(f"{record_id} 的简单描述需要单行文本")
        color = record.get("颜色")
        if not isinstance(color, str) or not re.fullmatch(r"#[0-9a-fA-F]{6}", color):
            raise ValueError(f"{record_id} 的颜色需要 #RRGGBB 格式")
        if not isinstance(record.get("维度"), dict) or "位置" not in record:
            raise ValueError(f"{record_id} 需要维度对象和位置字段")
        if record_id.startswith("n"):
            relation = record["维度"].get("与我的关系")
            value = relation.get("值") if isinstance(relation, dict) else None
            relationships[record_id] = bounded_number(value, 0, 1, f"{record_id} 的‘与我的关系’值")
        links = record.get("归属")
        if not isinstance(links, list) or any(not isinstance(link, str) for link in links):
            raise ValueError(f"{record_id} 的归属需要 ID 数组")
        records[record_id] = record

    memberships = []
    link_sets = {record_id: set(record["归属"]) for record_id, record in records.items()}
    errors = []
    for record_id, links in sorted(link_sets.items()):
        for other in sorted(links):
            pair = f"{record_id} → {other}"
            if other not in link_sets:
                errors.append(f"{pair} 引用了不存在的 ID")
            elif record_id[0] == other[0]:
                errors.append(f"{pair} 必须连接节点与普通记忆")
            elif record_id not in link_sets[other]:
                errors.append(f"{pair} 缺少反向归属")
            elif record_id.startswith("n"):
                memberships.append((record_id, other))
    if errors:
        raise ValueError("\n".join(errors))
    return records, tuple(memberships), relationships


def reinforce_memory(records_path: Path, memory_id: str, *, at: datetime) -> dict[str, RecallState]:
    """Apply one successful recall by ID, saving its direct and parent-node updates together."""
    if at.utcoffset() is None:
        raise ValueError("强化时刻必须带时区")
    path = records_path.resolve(strict=True)
    original = path.read_bytes()
    records, memberships, _ = validate_records(parse_json(original))
    if memory_id not in records:
        raise ValueError(f"不存在的记忆 ID：{memory_id}")

    updated = {}
    targets = [memory_id, *(node for node, member in memberships if member == memory_id)]
    for record_id in targets:
        record = records[record_id]
        state = read_recall_state(record)
        if state is None:
            raise ValueError(f"{record_id} 缺少遗忘状态")
        try:
            reinforced = state.reinforced_at(at, indirect=record_id != memory_id)
        except ValueError as error:
            raise ValueError(f"{record_id}：{error}") from error
        updated[record_id] = reinforced
        record.update({"上次强化时间": reinforced.last_reinforced.isoformat(),
                       "可回忆度": reinforced.initial_recall, "半衰期": reinforced.half_life_days})

    with stage_records_write(path, original, json_bytes(list(records.values()))) as staged:
        staged.replace(path)
    return updated


def validate_neighbors(data, ids):
    rows = data.get("neighbors") if isinstance(data, dict) else None
    if not isinstance(rows, dict):
        raise ValueError("近邻文件需要 neighbors 对象")
    missing = sorted(set(ids) - rows.keys())
    extra = sorted(rows.keys() - set(ids))
    if missing or extra:
        raise ValueError(f"近邻表 ID 不匹配，缺少 {missing}，多出 {extra}")
    result = {}
    seen_scores = {}
    for source in sorted(rows):
        entries = rows[source]
        if not isinstance(entries, list):
            raise ValueError(f"{source} 的近邻需要数组")
        targets = {}
        for entry in entries:
            target = entry.get("id") if isinstance(entry, dict) else None
            if not isinstance(target, str) or target not in rows or target == source or target in targets:
                raise ValueError(f"{source} → {target!r} 是无效、自身或重复的近邻 ID")
            score = bounded_number(entry.get("cosine"), -1, 1, f"{source} → {target} 的余弦值")
            reverse = seen_scores.get((target, source))
            if reverse is not None and not math.isclose(score, reverse, rel_tol=0, abs_tol=1e-6):
                raise ValueError(f"{source} ↔ {target} 的余弦值不一致：{score} 与 {reverse}")
            seen_scores[source, target] = targets[target] = score
        result[source] = tuple(sorted(targets.items(), key=lambda item: (-item[1], item[0])))
    return result
