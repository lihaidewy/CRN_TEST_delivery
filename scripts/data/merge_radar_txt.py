#!/usr/bin/env python3
"""Merge per-frame radar TXT files from case/seq folders into one CSV per case.

Expected input layout (paths are configurable below):
    DATA_ROOT/case1/seq000001/radar/000001.txt
    DATA_ROOT/case1/seq000002/radar/000002.txt

Each non-empty TXT must contain a header row and radar-point rows. The output
is written as DATA_ROOT/case1/radar.csv. Original TXT files are not modified.
"""

from __future__ import annotations

import csv
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple


# 在这里填写目标电脑上的完整绝对路径，不需要运行时传参。
INPUT_ROOT = Path(__file__).resolve().parents[2] / "data"   # 包含 case*/seq*/radar/*.txt
OUTPUT_ROOT = Path(__file__).resolve().parents[2] / "data"  # 每个 case 输出 radar.csv

CASE_GLOB = "case*"
SEQ_GLOB = "seq*"
RADAR_DIR_NAME = "radar"
TXT_GLOB = "*.txt"
OUTPUT_NAME = "radar.csv"

# Set True only when intentionally regenerating existing radar.csv files.
OVERWRITE_OUTPUT = False


def _frame_from_filename(path: Path) -> int:
    numbers = re.findall(r"\d+", path.stem)
    if not numbers:
        raise ValueError(f"雷达 TXT 文件名中找不到帧号: {path.name}")
    return int(numbers[-1])


def _read_txt(path: Path) -> Tuple[List[str], List[List[str]]]:
    lines = [line for line in path.read_text(encoding="utf-8-sig").splitlines()
             if line.strip() and not line.lstrip().startswith("#")]
    if not lines:
        return [], []

    first = lines[0]
    delimiter: Optional[str]
    if "\t" in first:
        delimiter = "\t"
    elif "," in first:
        delimiter = ","
    elif ";" in first:
        delimiter = ";"
    else:
        delimiter = None  # whitespace-delimited TXT

    if delimiter is None:
        rows = [line.split() for line in lines]
    else:
        rows = list(csv.reader(lines, delimiter=delimiter, skipinitialspace=True, strict=True))
    rows = [[cell.strip() for cell in row] for row in rows if row]
    if not rows:
        return [], []

    header = rows[0]
    if not header or any(not name for name in header):
        raise ValueError(f"表头为空或包含空列名: {path}")
    normalized = [name.casefold() for name in header]
    if len(set(normalized)) != len(normalized):
        raise ValueError(f"表头存在重复列名（忽略大小写）: {path}")
    data_rows = rows[1:]
    for line_number, row in enumerate(data_rows, start=2):
        if len(row) != len(header):
            raise ValueError(
                f"{path}:{line_number} 列数为 {len(row)}，表头列数为 {len(header)}"
            )
    return header, data_rows


def _case_inputs(case_dir: Path) -> List[Tuple[Path, Path]]:
    found: List[Tuple[Path, Path]] = []
    for seq_dir in sorted(case_dir.glob(SEQ_GLOB)):
        radar_dir = seq_dir / RADAR_DIR_NAME
        if radar_dir.is_dir():
            for txt_path in sorted(radar_dir.rglob(TXT_GLOB)):
                found.append((seq_dir, txt_path))
    return found


def _merge_case(case_dir: Path, output_case_dir: Path) -> Tuple[int, int, int, Path]:
    output_path = output_case_dir / OUTPUT_NAME
    if output_path.exists() and not OVERWRITE_OUTPUT:
        raise FileExistsError(
            f"输出文件已存在，不会覆盖: {output_path}\n"
            "确认要重做时，可先备份并删除该文件，或将脚本顶部 OVERWRITE_OUTPUT 改为 True。"
        )

    inputs = _case_inputs(case_dir)
    if not inputs:
        raise FileNotFoundError(
            f"没有找到 {SEQ_GLOB}/{RADAR_DIR_NAME}/{TXT_GLOB}: {case_dir}"
        )

    common_header: Optional[List[str]] = None
    frame_owner: Dict[int, Tuple[str, Path]] = {}
    merged_count = 0
    empty_count = 0

    # First pass validates headers and frame uniqueness before writing output.
    for seq_dir, txt_path in inputs:
        frame = _frame_from_filename(txt_path)
        previous = frame_owner.get(frame)
        if previous is not None:
            raise ValueError(
                f"case 内帧号重复: frame={frame} 同时出现在 "
                f"{previous[0]}/{previous[1].name} 和 {seq_dir.name}/{txt_path.name}。\n"
                "不能直接合并，否则两段雷达点会被当成同一帧；需先统一该 case 的帧号，"
                "并同步图片和 JSON 的帧号。"
            )
        frame_owner[frame] = (seq_dir.name, txt_path)

        header, data_rows = _read_txt(txt_path)
        if not header or not data_rows:
            empty_count += 1
        if not header:
            continue
        if common_header is None:
            common_header = header
        elif header != common_header:
            raise ValueError(
                f"TXT 表头或列顺序不一致: {txt_path}\n"
                f"期望: {common_header}\n实际: {header}"
            )
        merged_count += len(data_rows)

    if common_header is None:
        raise ValueError(f"所有雷达 TXT 都为空，无法确定 CSV 表头: {case_dir}")

    # Preserve every source column name and value. Add the canonical Frame
    # column from the filename unless the TXT already has Frame (any case).
    frame_column_index = next(
        (index for index, name in enumerate(common_header) if name.casefold() == "frame"),
        None,
    )
    add_frame_column = frame_column_index is None
    output_header = (["Frame"] + common_header) if add_frame_column else list(common_header)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", newline="", encoding="utf-8-sig", dir=output_path.parent,
            prefix=f".{OUTPUT_NAME}.", suffix=".tmp", delete=False,
        ) as handle:
            temp_path = Path(handle.name)
            writer = csv.writer(handle)
            writer.writerow(output_header)
            for seq_dir, txt_path in inputs:
                frame = _frame_from_filename(txt_path)
                header, data_rows = _read_txt(txt_path)
                if not header:
                    continue
                for row in data_rows:
                    if add_frame_column:
                        writer.writerow([frame] + row)
                    else:
                        try:
                            source_frame = int(row[frame_column_index])
                        except ValueError as error:
                            raise ValueError(
                                f"{txt_path} 的 Frame 列不是整数: {row[frame_column_index]!r}"
                            ) from error
                        if source_frame != frame:
                            raise ValueError(
                                f"{txt_path} 的 Frame 列值 {source_frame} 与文件名帧号 {frame} 不一致"
                            )
                        writer.writerow(row)

        if output_path.exists() and OVERWRITE_OUTPUT:
            temp_path.replace(output_path)
        else:
            # Hard-link creation is atomic and refuses to overwrite a file
            # created by another process after the initial existence check.
            os.link(str(temp_path), str(output_path))
            temp_path.unlink()
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()

    return len(inputs), empty_count, merged_count, output_path


def main() -> int:
    if not INPUT_ROOT.is_dir():
        print(f"[错误] 输入数据目录不存在: {INPUT_ROOT}", file=sys.stderr)
        return 2

    case_dirs = [path for path in sorted(INPUT_ROOT.glob(CASE_GLOB)) if path.is_dir()]
    if not case_dirs:
        print(f"[错误] 没找到 case 目录 ({CASE_GLOB}): {INPUT_ROOT}", file=sys.stderr)
        return 2

    failed = False
    for case_dir in case_dirs:
        try:
            output_case_dir = OUTPUT_ROOT / case_dir.name
            file_count, empty_count, point_count, output_path = _merge_case(
                case_dir, output_case_dir)
        except Exception as error:
            failed = True
            print(f"[失败] {case_dir.name}: {error}", file=sys.stderr)
            continue
        print(
            f"[完成] {case_dir.name}: TXT={file_count}, 空文件={empty_count}, "
            f"雷达点={point_count}, CSV={output_path}"
        )

    if failed:
        print("[结束] 有 case 未生成 CSV；请先修复对应问题后重跑。", file=sys.stderr)
        return 1
    print("[结束] 全部 case 已完成。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
