"""Generate WordSea memory graphs from the project root."""

import argparse
from dataclasses import asdict
from datetime import UTC, datetime
import hashlib
import os
from pathlib import Path
import platform
from shutil import copy2
from tempfile import TemporaryDirectory
from time import perf_counter

from .axis import (AXIS_TEXT, MAX_ORDER_STEP_PX, NODE_ORDER_TOLERANCE, SCALAR_ORDER_TOLERANCE, TIME_ORDER_TOLERANCE,
                   DrawingAxis, drawing_axis)
from .dimensions import DIMENSIONS, GOODNESS_DIMENSION, RELATION_DIMENSION, TIME_DIMENSION, select_dimension_graphs
from .forgetting import recall_font_size
from .inputs import (bounded_number, json_bytes, parse_json, parse_timestamp, read_json, read_recall_state,
                     stage_records_write, validate_neighbors, validate_records)
from .layout import (COMPACTION_FACTORS, DEFAULT_COSINE_CUTOFF, DEFAULT_MEMORY_SEMANTIC_STRENGTH,
                     DEFAULT_NODE_GAP, FIELD_COST_WEIGHT, GRAVITY_FIELDS, QUALITY_TOLERANCE,
                     RECOVERY_FIELD, RECOVERY_FORCE_CAP_PX, RECOVERY_NEIGHBORHOOD_PX, RECOVERY_SCALE_PX,
                     solve)
from .neighbors import encode_neighbors
from .render import TEXT_HALO_GRAY, SimHei, render_png

DEFAULT_NODE_SIZE = 56
GRAPH_FILENAMES = {TIME_DIMENSION: "time", GOODNESS_DIMENSION: "goodness", RELATION_DIMENSION: "relationship"}


def _sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _file(path):
    return {"path": str(path), "sha256": _sha256(path)}


def _measure_labels(records, font_sizes, axis_labels=AXIS_TEXT):
    glyphs = {}
    with SimHei() as font:
        for record_id, record in records.items():
            try:
                glyphs[record_id] = font.glyph(record["简单描述"], font_sizes[record_id])
            except (ValueError, OSError) as error:
                raise ValueError(f"{record_id}：{error}") from error
        axis_glyphs = tuple(font.glyph(label, 14) for label in axis_labels)
    return glyphs, axis_glyphs


def _drawing_sizes(records, render_time, node_size, text_size):
    font_sizes = {}
    recall_values = {}
    for record_id, record in records.items():
        state = read_recall_state(record)
        if state is None:
            font_sizes[record_id] = node_size if record_id.startswith("n") else text_size
            continue
        try:
            recall = state.recall_at(render_time)
        except ValueError as error:
            raise ValueError(f"{record_id}：{error}") from error
        recall_values[record_id] = recall
        font_sizes[record_id] = recall_font_size(record_id, recall)
    return font_sizes, recall_values


def _publish(records_path, original_records, updated_records, output, files):
    with stage_records_write(records_path, original_records, updated_records) as staged_records:
        output.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".wordsea-render-", dir=output) as folder:
            staging = Path(folder)
            previous = staging / "previous"
            previous.mkdir()
            for name, content in files.items():
                target = output / name
                if target.exists():
                    copy2(target, previous / name)
                (staging / name).write_bytes(content)
            published = []
            try:
                for name in files:
                    (staging / name).replace(output / name)
                    published.append(name)
                if records_path.read_bytes() != original_records:
                    raise RuntimeError("绘图期间记忆库已修改，请重新出图")
                staged_records.replace(records_path)
            except (OSError, RuntimeError):
                for name in reversed(published):
                    backup = previous / name
                    if backup.exists():
                        backup.replace(output / name)
                    else:
                        (output / name).unlink()
                raise


def _solve_graph(args, glyphs, colors, axis, axis_glyphs, rows, memberships, solve_options):
    assigned = {member for _, member in memberships}
    values = {record_id: value for record_id, value in axis.values.items()
              if solve_options.get("order_tolerance") is not None or args.memory_axis_scope == "all"
              or record_id not in assigned}
    started = perf_counter()
    result = solve({record_id: glyph.size for record_id, glyph in glyphs.items()}, rows, memberships,
                   values, tuple(glyph.size for glyph in axis_glyphs), axis_tick_values=axis.tick_values,
                   **solve_options)
    solved = perf_counter()
    png = render_png(result, glyphs, colors, args.opacity, axis_glyphs,
                     node_opacity=args.node_opacity, text_halo=args.text_halo)
    timings = {"layout_seconds": solved - started, "rendering_seconds": perf_counter() - solved}
    return result, png, timings


def _graph_data(result, records, font_sizes, recall_values, input_kind):
    positions = {}
    for record_id, box in result.boxes.items():
        position = {"center_px": box.center, "text_box_px": asdict(box), "font_size_px": font_sizes[record_id],
                    "record": records[record_id]}
        if record_id in recall_values:
            position["recall_at_render"] = recall_values[record_id]
        positions[record_id] = position
    return {"input_kind": input_kind, "canvas_px": {"width": result.width, "height": result.height},
            "coordinate_system": "top-left origin; x right; y down; exclusive right and bottom",
            "positions": positions, "node_field_scale_xy_px": result.fields, "metrics": result.metrics}


def _updated_records(records, font_sizes, graph_positions, *, multiple):
    updated = []
    for record_id, record in records.items():
        if multiple:
            positions = {dim: graph_positions[dim].get(record_id, {}).get("text_box_px") for dim in DIMENSIONS}
            size = font_sizes.get(record_id) if any(box is not None for box in positions.values()) else None
        else:
            box = graph_positions[RELATION_DIMENSION][record_id]["text_box_px"]
            previous = record["位置"]
            positions = ({**previous, RELATION_DIMENSION: box}
                         if isinstance(previous, dict) and RELATION_DIMENSION in previous else box)
            size = font_sizes[record_id]
        updated.append({**record, "大小": size, "位置": positions})
    return updated


def _run(args):
    bounded_number(args.opacity, 0, 1, "普通记忆不透明度")
    bounded_number(args.node_opacity, 0, 1, "背景节点不透明度")
    bounded_number(args.gravity, 0, 1, "归属引力强度")
    bounded_number(args.overlap_limit, 0, 1, "遮盖上限")
    bounded_number(args.axis_strength, 0, 1, "参考轴强度")
    bounded_number(args.memory_axis_strength, 0, 1, "普通记忆的轴强度")
    unassigned_strength = args.memory_axis_strength if args.unassigned_axis_strength is None else bounded_number(
        args.unassigned_axis_strength, 0, 1, "无归属记忆的关系轴强度")
    bounded_number(args.threads, 1, 8, "CPU 线程数")
    memory_semantic_strength = args.memory_semantic_strength
    if memory_semantic_strength is None:
        memory_semantic_strength = DEFAULT_MEMORY_SEMANTIC_STRENGTH[args.gravity_field]
    bounded_number(memory_semantic_strength, 0, 1, "普通记忆间的语义作用强度")
    bounded_number(args.cosine_cutoff, -1, 1, "余弦阈值")
    if min(args.node_size, args.text_size, args.iterations, args.restarts) < 1:
        raise ValueError("字号、迭代和重启次数必须为正整数")
    render_time = (parse_timestamp(args.render_time, "出图时刻") if args.render_time is not None
                   else datetime.now(UTC))
    time_origin = None
    if args.time_origin is not None:
        time_origin = datetime.fromisoformat(args.time_origin)
        if time_origin.utcoffset() is None:
            raise ValueError("时间轴零点必须是带时区的 ISO 时间")
    records_path = args.records.resolve(strict=True)
    original_records = records_path.read_bytes()
    records, memberships, relationships = validate_records(parse_json(original_records))
    if time_origin is None:
        graph_members = {RELATION_DIMENSION: (set(records), memberships)}
        if args.memory_axis_strength or unassigned_strength:
            for rid, record in records.items():
                if rid.startswith("m") and (args.memory_axis_scope == "all" or not record["归属"]):
                    relation = record["维度"].get(RELATION_DIMENSION)
                    if isinstance(relation, dict) and relation.get("值") is not None:
                        relationships[rid] = bounded_number(relation["值"], 0, 1, f"{rid} 的‘与我的关系’值")
        axes = {RELATION_DIMENSION: DrawingAxis(AXIS_TEXT, relationships)}
    else:
        graph_members = select_dimension_graphs(records, memberships)
        axes = {dimension: drawing_axis(dimension, {record_id: records[record_id] for record_id in sorted(ids)},
                                       time_origin) for dimension, (ids, _) in graph_members.items()}
    drawn_ids = set().union(*(ids for ids, _ in graph_members.values()))
    drawn_records = {record_id: record for record_id, record in records.items() if record_id in drawn_ids}
    font_sizes, recall_values = _drawing_sizes(drawn_records, render_time, args.node_size, args.text_size)
    metadata = {"records": {"path": str(args.records), "sha256": hashlib.sha256(original_records).hexdigest()}}
    times = {}
    started = perf_counter()
    if args.model:
        rows, encoder = encode_neighbors(records, args.model, args.cosine_cutoff, args.threads)
        for field in ("encoder_seconds", "neighbors_seconds"):
            times[field] = encoder.pop(field)
        metadata["encoder"] = encoder
    else:
        rows = validate_neighbors(read_json(args.neighbors), records)
        metadata["neighbors"] = _file(args.neighbors)
        times["neighbor_input_seconds"] = perf_counter() - started

    started = perf_counter()
    labels = tuple(dict.fromkeys(label for axis in axes.values() for label in axis.labels))
    glyphs, axis_glyphs = _measure_labels(drawn_records, font_sizes, labels)
    axis_glyph_by_label = dict(zip(labels, axis_glyphs, strict=True))
    times["measurement_seconds"] = perf_counter() - started
    solve_options = {
        "overlap_limit": args.overlap_limit, "iterations": args.iterations, "restarts": args.restarts,
        "seed": args.seed, "axis_strength": args.axis_strength, "gravity": args.gravity, "node_gap": args.node_gap,
        "gravity_field": args.gravity_field, "memory_axis_strength": args.memory_axis_strength,
        "coverage_direction": args.coverage_direction, "close_local_gaps": args.close_local_gaps,
        "center_unassigned": args.center_unassigned, "unassigned_axis_strength": unassigned_strength,
        "memory_semantic_strength": memory_semantic_strength, "cosine_cutoff": args.cosine_cutoff,
        "reserve_axis_labels": time_origin is not None,
    }
    files, graph_positions, graph_parameters, summaries = {}, {}, {}, []
    for dimension, (ids, links) in graph_members.items():
        axis = axes[dimension]
        graph_glyphs = {record_id: glyphs[record_id] for record_id in sorted(ids)}
        colors = {record_id: records[record_id]["颜色"] for record_id in graph_glyphs}
        graph_rows = {record_id: tuple((target, score) for target, score in rows[record_id] if target in ids)
                      for record_id in graph_glyphs}
        ticks = tuple(axis_glyph_by_label[label] for label in axis.labels)
        options = solve_options.copy()
        if time_origin is not None:
            options.update(order_tolerance=TIME_ORDER_TOLERANCE if dimension == TIME_DIMENSION else SCALAR_ORDER_TOLERANCE,
                           node_order_tolerance=NODE_ORDER_TOLERANCE,
                           max_order_step_px=MAX_ORDER_STEP_PX, time_axis=dimension == TIME_DIMENSION)
            if args.memory_axis_scope == "unassigned":
                options["memory_axis_strength"] = 0
        result, png, timings = _solve_graph(args, graph_glyphs, colors, axis, ticks, graph_rows, links, options)
        data = _graph_data(result, records, font_sizes, recall_values, args.input_kind)
        graph_positions[dimension] = data["positions"]
        graph_parameters[dimension] = {"semantic_edges": result.metrics["semantic_edge_count"],
                                       "search": result.search, "timing": timings}
        if time_origin is None:
            layout_name, png_name = "layout.json", "memory_graph.png"
        else:
            filename = GRAPH_FILENAMES[dimension]
            layout_name, png_name = f"{filename}.layout.json", f"{filename}.png"
            data["dimension"] = dimension
            graph_parameters[dimension].update(order_tolerance=options["order_tolerance"],
                                               node_order_tolerance=options["node_order_tolerance"],
                                               max_order_step_px=options["max_order_step_px"])
            data["axis"] = {"x_px": result.axis.x, "ticks": [
                {"label": label, "y_px": level} for label, level in zip(axis.labels, result.axis.levels, strict=True)
            ]}
            if dimension == TIME_DIMENSION:
                data["axis"]["time_origin"] = time_origin.isoformat()
                data["axis"]["label_boxes_px"] = [
                    {"top": top, "bottom": top + glyph.height}
                    for (_, top), glyph in zip(result.axis.labels, ticks, strict=True)
                ]
        files[layout_name] = json_bytes(data)
        files[png_name] = png
        label = args.input_kind if time_origin is None else dimension
        summaries.append(f"{label} · {len(ids)} 条记录 · {result.width} × {result.height} px · "
                         f"语义边 {result.metrics['semantic_edge_count']} · 归属引力关系 {len(links)} · "
                         f"前景最大遮盖 {result.metrics['maximum_coverage_ratio']:.2%}")

    updated_records = _updated_records(records, font_sizes, graph_positions, multiple=time_origin is not None)
    font_path = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts" / "simhei.ttf"
    fixed_ids = drawn_ids - recall_values.keys()
    parameters = {
        "input_kind": args.input_kind, "inputs": metadata,
        "python": platform.python_version(), "platform": platform.platform(),
        "font": {"face": SimHei.face, "file": _file(font_path) if font_path.is_file() else None},
        "render_time": render_time.isoformat(), "dynamic_font_size_records": len(recall_values),
        "node_size_px": args.node_size if any(record_id.startswith("n") for record_id in fixed_ids) else None,
        "text_size_px": args.text_size if any(record_id.startswith("m") for record_id in fixed_ids) else None,
        "axis_size_px": 14,
        "opacity": args.opacity, "overlap_limit": args.overlap_limit, "axis_strength": args.axis_strength,
        "memory_axis_strength": args.memory_axis_strength, "memory_axis_scope": args.memory_axis_scope,
        "unassigned_axis_strength": unassigned_strength,
        "coverage_direction": args.coverage_direction,
        "close_local_gaps": args.close_local_gaps,
        "center_unassigned": args.center_unassigned,
        "node_opacity": args.node_opacity, "node_gap_px": args.node_gap, "text_halo_px": int(args.text_halo),
        "text_halo_color": "#" + f"{TEXT_HALO_GRAY:02X}" * 3 if args.text_halo else None,
        "text_halo_opacity": args.opacity if args.text_halo else 0.0,
        "gravity": args.gravity, "gravity_field": args.gravity_field, "field_cost_weight": FIELD_COST_WEIGHT,
        "memory_semantic_strength": memory_semantic_strength,
        "cosine_cutoff": args.cosine_cutoff,
        "seed": args.seed, "iterations_per_scale": args.iterations, "restarts": args.restarts,
        "compaction_factors": COMPACTION_FACTORS, "quality_tolerance": QUALITY_TOLERANCE,
        "padding_px": 0, "background": "#FFFFFF", "timing": times,
        "sources_sha256": {path.name: _sha256(path) for path in sorted(Path(__file__).parent.glob("*.py"))},
    }
    if time_origin is None:
        legacy = graph_parameters[RELATION_DIMENSION]
        times.update(legacy["timing"])
        parameters.update(semantic_edges=legacy["semantic_edges"], search=legacy["search"])
    else:
        parameters.update(time_origin=time_origin.isoformat(), graphs=graph_parameters, reserve_axis_labels=True)
    if args.gravity_field == RECOVERY_FIELD:
        parameters["membership_recovery"] = {
            "neighborhood_px": RECOVERY_NEIGHBORHOOD_PX,
            "saturation_excess_px": RECOVERY_SCALE_PX,
            "force_cap_px": RECOVERY_FORCE_CAP_PX,
        }
    files["parameters.json"] = json_bytes(parameters)
    input_paths = {records_path}
    if args.neighbors:
        input_paths.add(args.neighbors.resolve())
    if any((args.output / name).resolve() in input_paths for name in files):
        raise ValueError("输出文件路径与输入文件冲突")
    _publish(records_path, original_records, json_bytes(updated_records), args.output, files)
    for summary in summaries:
        print(summary)
    print(f"输出 {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True, help="可写的绘图记录 JSON，出图后回写大小和位置")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--neighbors", type=Path, help="按 ID 对齐的余弦近邻 JSON")
    source.add_argument("--model", type=Path, help="本地中文 BGE 编码权重目录")
    parser.add_argument("--output", type=Path, required=True, help="输出目录")
    parser.add_argument("--render-time", help="带时区的 ISO 出图时刻，默认使用开始出图时的当前时间")
    parser.add_argument("--time-origin", help="带时区的会话零点。指定时输出三张维度图，省略时使用单图入口")
    parser.add_argument("--input-kind", choices=("formal", "synthetic", "unspecified"), default="unspecified")
    parser.add_argument("--cosine-cutoff", type=float, default=DEFAULT_COSINE_CUTOFF,
                        help="余弦相似度需要高于此值才产生语义作用")
    parser.add_argument("--threads", type=int, default=4, help="编码器 CPU 线程数")
    parser.add_argument("--node-size", type=int, default=DEFAULT_NODE_SIZE, help="无遗忘状态的节点字号，默认 56 px")
    parser.add_argument("--node-opacity", type=float, default=0.25)
    parser.add_argument("--text-halo", action=argparse.BooleanOptionalAction, default=True,
                        help="按小字的不透明度绘制 1 px 淡灰色描边")
    parser.add_argument("--node-gap", type=int, default=DEFAULT_NODE_GAP, help="背景字框之间至少留出的像素")
    parser.add_argument("--gravity", type=float, default=0.75)
    parser.add_argument("--gravity-field", choices=GRAVITY_FIELDS, default="glyph-ellipse")
    parser.add_argument("--memory-semantic-strength", type=float,
                        help="仅调整普通记忆之间的语义作用，中心模式默认 1，其余模式默认 0.5")
    parser.add_argument("--text-size", type=int, default=20, help="无遗忘状态的普通记忆字号，默认 20 px")
    parser.add_argument("--opacity", type=float, default=0.5)
    parser.add_argument("--overlap-limit", type=float, default=0.20)
    parser.add_argument("--axis-strength", type=float, default=0.30)
    parser.add_argument("--coverage-direction", choices=("shortest", "axis-aware"), default="axis-aware",
                        help="轴误差增大时允许有限横移；画布限宽采用同种子最短位移基线")
    parser.add_argument("--memory-axis-strength", type=float,
                        help="普通记忆沿关系轴的软定位强度，0 表示关闭")
    parser.add_argument("--no-local-compaction", dest="close_local_gaps", action="store_false",
                        help="关闭限宽候选的同行空隙收紧，复现只做轴向避让的对照")
    parser.add_argument("--no-center-unassigned", dest="center_unassigned", action="store_false",
                        help="关闭无归属记忆在本行空位内向图中央靠拢")
    parser.add_argument("--memory-axis-scope", choices=("unassigned", "all"), default="all",
                        help="将普通记忆的轴力施加于无归属条目或所有普通条目")
    parser.add_argument("--unassigned-axis-strength", type=float,
                        help="默认 0.05；如显式指定普通记忆轴力，省略此项时沿用该值")
    parser.add_argument("--iterations", type=int, default=96)
    parser.add_argument("--restarts", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.memory_axis_strength is None:
        args.memory_axis_strength = 0.025
        if args.unassigned_axis_strength is None:
            args.unassigned_axis_strength = 0.05
    try:
        _run(args)
    except (ValueError, OSError, ImportError, RuntimeError) as error:
        parser.exit(1, f"出图失败：{error}\n")


if __name__ == "__main__":
    main()
