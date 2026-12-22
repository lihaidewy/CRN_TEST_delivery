"""Shared camera-first frame discovery, independent of radar rows and GPU code."""
from dataclasses import dataclass
from pathlib import Path
import random
import re
from string import Formatter

FRAME_SELECTION_POLICY = 'json_image_pairs_allow_empty_radar_v1'


@dataclass(frozen=True)
class CameraFrames:
    frames: tuple
    missing_images: tuple
    ignored_files: int


def _template_pattern(template):
    if not template or Path(template).is_absolute() or '..' in Path(template).parts:
        raise ValueError('文件名模板必须是目录内相对路径，且不能包含 ..。')
    pieces, fields = [], 0
    for literal, field, spec, conversion in Formatter().parse(template):
        pieces.append(re.escape(literal))
        if field is not None:
            if field != 'frame' or conversion or (spec and spec != 'd' and not re.fullmatch(r'\d+d', spec)):
                raise ValueError('文件名模板只支持 {frame}、{frame:d} 或 {frame:06d} 等整数帧号。')
            fields += 1
            pieces.append(r'(?P<frame>-?\d+)')
    if fields != 1:
        raise ValueError('文件名模板必须且只能包含一个 frame 字段。')
    return re.compile('^' + ''.join(pieces) + '$')


def discover_camera_frames(image_dir, annotation_dir, image_template, annotation_template):
    image_dir, annotation_dir = Path(image_dir), Path(annotation_dir)
    for directory in (image_dir, annotation_dir):
        if not directory.is_dir():
            raise FileNotFoundError(f'数据目录不存在：{directory}')
    pattern = _template_pattern(annotation_template)
    _template_pattern(image_template)
    paired, missing, ignored = [], [], 0
    for path in annotation_dir.rglob('*'):
        if not path.is_file():
            continue
        relative = path.relative_to(annotation_dir).as_posix()
        match = pattern.fullmatch(relative)
        if match is None:
            ignored += 1
            continue
        frame = int(match.group('frame'))
        # Require the configured zero-padding/prefix/suffix exactly; do not guess.
        if annotation_template.format(frame=frame) != relative:
            ignored += 1
            continue
        if (image_dir / image_template.format(frame=frame)).is_file():
            paired.append(frame)
        else:
            missing.append(frame)
    return CameraFrames(tuple(sorted(paired)), tuple(sorted(missing)), ignored)


def describe_camera_frames(inventory):
    return (f'JSON/图片配对={len(inventory.frames)}；JSON 缺对应图片={len(inventory.missing_images)}；'
            f'文件名不匹配模板={inventory.ignored_files}。雷达 CSV 不决定候选帧。')


def select_camera_frames(inventory, text=None, limit=5, seed=None):
    if limit < 1:
        raise ValueError('抽样帧数必须为正数。')
    if text is not None:
        frames = [int(value.strip()) for value in text.split(',') if value.strip()]
        if not frames:
            raise ValueError('--frames 必须至少指定一个帧号。')
        invalid = sorted(set(frames) - set(inventory.frames))
        if invalid:
            raise FileNotFoundError(f'指定帧缺少匹配的 JSON 或图片（或文件名不符合模板）：{invalid}')
        return list(dict.fromkeys(frames))
    if not inventory.frames:
        raise FileNotFoundError('没有 JSON/图片配对帧；请检查目录和文件名模板。')
    return sorted(random.Random(seed).sample(inventory.frames, min(limit, len(inventory.frames))))
