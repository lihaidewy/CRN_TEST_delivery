"""Shared CSV header detection helpers for scene setup and radar ingestion."""

from __future__ import annotations

import csv
import re
import unicodedata
from pathlib import Path


COLUMN_ALIASES = {
    'frame': {
        'frame', 'frameid', 'frameindex', 'frameidx', 'framenum',
        'framenumber', 'frameno',
    },
    'radial_speed': {
        'speed', 'speedmps', 'radialspeed', 'radialspeedmps',
        'radialvelocity', 'radialvelocitymps', 'radialvel',
        'velocityradial', 'velocityradialmps', 'vr', 'doppler',
        'dopplerspeed', 'dopplervelocity',
    },
    'x': {'x', 'xm', 'xmeter', 'xmeters', 'radarx', 'radarxm', 'localx', 'posx', 'positionx'},
    'y': {'y', 'ym', 'ymeter', 'ymeters', 'radary', 'radarym', 'localy', 'posy', 'positiony'},
    'range': {
        'range', 'rangem', 'rangemeter', 'rangemeters', 'slantrange',
        'slantrangem', 'distance', 'distancem', 'radarrange', 'radarrangem',
    },
    'azimuth': {
        'angle', 'angledeg', 'anglerad', 'azimuth', 'azimuthdeg',
        'azimuthrad', 'horizontalazimuth', 'horizontalangle', 'bearing',
        'bearingdeg', 'bearingrad',
    },
}


def normalize_header(value: str) -> str:
    """Normalize case, BOM, whitespace and punctuation while retaining letters/digits."""
    text = unicodedata.normalize('NFKC', str(value)).lstrip('\ufeff').strip().casefold()
    return re.sub(r'[^a-z0-9]+', '', text)


def detect_csv_dialect(sample: str) -> csv.Dialect:
    try:
        return csv.Sniffer().sniff(sample, delimiters=',;\t|')
    except csv.Error:
        return csv.excel


def read_csv_header(path: Path) -> list[str]:
    """Read only the CSV header, supporting common comma/semicolon/tab delimiters."""
    with path.open('r', newline='', encoding='utf-8-sig') as handle:
        sample = handle.read(65536)
        if not sample.strip():
            raise ValueError(f'CSV 文件为空：{path}')
        dialect = detect_csv_dialect(sample)
        handle.seek(0)
        try:
            headers = next(csv.reader(handle, dialect))
        except StopIteration as exc:
            raise ValueError(f'CSV 文件没有表头：{path}') from exc
    headers = [str(header).strip().lstrip('\ufeff') for header in headers]
    if not headers or any(not header for header in headers):
        raise ValueError(f'CSV 表头含有空列名：{path}')
    normalized = [normalize_header(header) for header in headers]
    if len(set(normalized)) != len(normalized):
        raise ValueError(f'CSV 表头存在忽略大小写/标点后重复的列名：{headers}')
    return headers


def suggest_csv_columns(headers: list[str], keys: tuple[str, ...] | list[str]) -> tuple[dict[str, str], dict[str, list[str]]]:
    """Return uniquely recognized headers and ambiguous candidates by semantic key."""
    normalized_to_header = {normalize_header(header): header for header in headers}
    suggestions: dict[str, str] = {}
    ambiguous: dict[str, list[str]] = {}
    for key in keys:
        matches = [header for normalized, header in normalized_to_header.items()
                   if normalized in COLUMN_ALIASES.get(key, set())]
        if len(matches) == 1:
            suggestions[key] = matches[0]
        elif len(matches) > 1:
            ambiguous[key] = matches
    return suggestions, ambiguous


def resolve_csv_columns(
        headers: list[str], configured: dict[str, str], keys: tuple[str, ...] | list[str]
) -> dict[str, str]:
    """Resolve configured header names against this CSV, with case/alias fallback."""
    normalized_to_headers: dict[str, list[str]] = {}
    for header in headers:
        normalized_to_headers.setdefault(normalize_header(header), []).append(header)

    resolved: dict[str, str] = {}
    errors: list[str] = []
    for key in keys:
        configured_name = str(configured.get(key, '')).strip()
        configured_norm = normalize_header(configured_name)
        exact_matches = normalized_to_headers.get(configured_norm, []) if configured_norm else []
        if len(exact_matches) == 1:
            resolved[key] = exact_matches[0]
            continue
        if len(exact_matches) > 1:
            errors.append(f'{key}: configured name {configured_name!r} is ambiguous')
            continue

        aliases = COLUMN_ALIASES.get(key, set())
        alias_matches = [header for normalized, candidates in normalized_to_headers.items()
                         if normalized in aliases for header in candidates]
        if len(alias_matches) == 1:
            resolved[key] = alias_matches[0]
        elif not alias_matches:
            errors.append(f'{key}: configured {configured_name!r} not found; no known alias found')
        else:
            errors.append(f'{key}: ambiguous aliases {alias_matches}')
    if errors:
        raise ValueError(f'Cannot map required radar CSV columns: {"; ".join(errors)}. Available: {headers}')
    return resolved
