"""Training manifests: discovery, path normalization and inspection.

Manifests are JSONL files of ``{"audio": ..., "text": ...}`` (optionally
``ref_audio``). voxcpm's loader resolves relative audio paths against the
manifest's directory, but manifests written by ``lora_ft_webui`` /
``convert_dataset.py`` are relative to the VoxCPM checkout the webui ran from
(``data/<name>/wavs/...``). ``legacy_root`` is that checkout; runs get copies of
their manifests with absolute paths, so both layouts train correctly.
"""

from __future__ import annotations

import copy
import functools
import hashlib
import json
import os
import random
import statistics
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path, PureWindowsPath

import numpy as np
import soundfile as sf

MANIFEST_GLOB = "*.jsonl"
ASR_FILE = "asr.json"  # next to a manifest: {"<audio as written>": {"language": ...}} for ASR-made texts
ALIGN_FILE = "align.json"  # next to a manifest: per-clip alignment checks (checks.py)
# Next to a manifest: {"clips": ["<audio as written>", ...]} dropped in review. They
# stay in the manifest (stable indices, easy to restore) but not in training runs.
EXCLUDED_FILE = "excluded.json"
MAX_REPORTED = 20  # errors / warnings listed individually
NO_TEXT = "missing 'text'"
SHORT_CLIP_S = 0.3
LONG_CLIP_S = 30.0


def legacy_root(data_dir: Path) -> Path:
    """The webui's working directory: the folder that holds ``data/`` and ``lora/``."""
    return data_dir.resolve().parent


def scan(data_dir: Path) -> list[str]:
    """Return manifest ids (POSIX paths relative to ``data_dir``)."""
    data_dir = data_dir.resolve()
    if not data_dir.is_dir():
        return []
    ids = (p.relative_to(data_dir) for p in data_dir.rglob(MANIFEST_GLOB))
    # Hidden folders hold work in progress, e.g. an import's staging dir.
    return sorted(p.as_posix() for p in ids if not any(part.startswith(".") for part in p.parts))


def resolve(data_dir: Path, dataset_id: str) -> Path:
    """Look up one manifest by id, refusing paths outside ``data_dir``."""
    data_dir = data_dir.resolve()
    path = (data_dir / dataset_id).resolve()
    if not path.is_relative_to(data_dir) or path.suffix != ".jsonl" or not path.is_file():
        raise KeyError(f"Unknown dataset: {dataset_id}")
    return path


def local_path(value: str) -> Path:
    """A path as written in a manifest or config. Files written on Windows (the
    webui's) may use backslashes; in a relative path they are separators on any
    system (on Linux a backslash would otherwise be part of a file name)."""
    if "\\" in value and not PureWindowsPath(value).drive:
        value = PureWindowsPath(value).as_posix()
    return Path(value)


def _resolve_audio(value: str, manifest_dir: Path, root: Path | None) -> str:
    path = local_path(value).expanduser()
    if path.is_absolute():
        return str(path)
    candidates = [manifest_dir / path] + ([root / path] if root else [])
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate.resolve())
    return str(candidates[0].resolve())


def _parse_line(line: str, untranscribed: bool = False) -> tuple[dict | None, str | None]:
    """(entry, None) for a usable manifest line, (None, why not) otherwise,
    (None, None) for a blank one. The one rule for what counts as a clip.
    A clip without text (not transcribed yet) is usable only with
    ``untranscribed``; its text reads as ""."""
    if not line.strip():
        return None, None
    try:
        entry = json.loads(line)
    except json.JSONDecodeError as e:
        return None, f"invalid JSON ({e.msg})"
    if not isinstance(entry, dict) or not isinstance(entry.get("audio"), str) or not entry["audio"]:
        return None, "missing 'audio' path"
    text = entry.get("text")
    if not isinstance(text, str) or not text.strip():
        if not untranscribed or not (text is None or isinstance(text, str)):
            return None, NO_TEXT
        entry["text"] = ""
    return entry, None


def read_manifest(path: Path, root: Path | None = None, untranscribed: bool = False) -> tuple[list[dict], list[str]]:
    """Parse a manifest, making audio paths absolute.

    Returns the usable entries and one error per malformed line. Clips without
    text are left out (training can't use them), unless ``untranscribed``.
    Cached until the manifest changes: resolving every clip's path on disk is
    too slow to repeat for every request. Manifests are rewritten by renaming a
    new file over them, so a change also gives a new st_ino (see read_sidecar).
    """
    path = path.resolve()
    st = path.stat()
    entries, errors = _parsed(str(path), st.st_mtime_ns, st.st_size, st.st_ino, str(root or ""), untranscribed)
    copies = [{k: copy.deepcopy(v) if isinstance(v, dict | list) else v for k, v in e.items()} for e in entries]
    return copies, list(errors)  # callers may change their entries


@functools.lru_cache(maxsize=32)
def _parsed(
    path_: str, mtime_ns: int, size: int, file_id: int, root_: str, untranscribed: bool
) -> tuple[tuple[dict, ...], tuple[str, ...]]:
    path, root = Path(path_), Path(root_) if root_ else None
    entries, errors = [], []
    manifest_dir = path.parent
    with path.open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            entry, error = _parse_line(line, untranscribed)
            if error:
                errors.append(f"Line {lineno}: {error}")
            if entry is None:
                continue
            entry["audio"] = _resolve_audio(entry["audio"], manifest_dir, root)
            if isinstance(entry.get("ref_audio"), str) and entry["ref_audio"]:
                entry["ref_audio"] = _resolve_audio(entry["ref_audio"], manifest_dir, root)
            entries.append(entry)
    return tuple(entries), tuple(errors)


def rewrite_manifest(path: Path, change, backup: bool = True) -> int:
    """Apply ``change(entry) -> entry | None`` (None: unchanged) to each usable
    entry (clips without text too: text ""), in place: other lines and keys stay
    as written. The first time, the original is kept as ``<name>.orig``. Returns
    the number of entries changed."""
    # Lines as read_manifest sees them: split at line ends only (splitlines would also split
    # at U+2028 / U+0085, which json.dumps leaves in a transcript).
    lines = path.read_text(encoding="utf-8").split("\n")
    if lines[-1] == "":
        lines.pop()
    changed = 0
    for n, line in enumerate(lines):
        entry, _ = _parse_line(line, untranscribed=True)
        if entry is not None and (new := change(entry)) is not None:
            lines[n] = json.dumps(new, ensure_ascii=False)
            changed += 1
    if changed:
        original = path.with_name(path.name + ".orig")
        if backup and not original.exists():
            original.write_bytes(path.read_bytes())
        tmp = path.with_name(f".{path.name}.tmp")
        tmp.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
        tmp.replace(path)
    return changed


def excluded_keys(manifest_dir: Path) -> set[str]:
    return set(read_sidecar(manifest_dir / EXCLUDED_FILE).get("clips", []))


def set_dropped(path: Path, root: Path | None, index: int, dropped: bool) -> None:
    """Drop the ``index``-th clip from training (or restore it)."""
    entries = _entries_for_review(path, root)
    if not 0 <= index < len(entries):
        raise KeyError(f"No clip {index} in this dataset.")
    manifest_dir = path.resolve().parent
    keys = excluded_keys(manifest_dir)
    key = row_key(entries[index][0], manifest_dir)
    _write_excluded(manifest_dir, keys | {key} if dropped else keys - {key})


def drop_flagged(path: Path, root: Path | None, flag: str) -> int:
    """Drop every clip whose current check has ``flag``; returns how many were
    newly dropped."""
    manifest_dir = path.resolve().parent
    checks = read_sidecar(manifest_dir / ALIGN_FILE).get("clips", {})
    keys = excluded_keys(manifest_dir)
    new = set()
    for audio, text in _entries_for_review(path, root):
        key = row_key(audio, manifest_dir)
        check = checks.get(key)
        if check and check.get("text") == text_key(text) and flag in check["flags"] and key not in keys:
            new.add(key)
    if new:
        _write_excluded(manifest_dir, keys | new)
    return len(new)


def _write_excluded(manifest_dir: Path, keys: set[str]) -> None:
    tmp = manifest_dir / f".{EXCLUDED_FILE}.tmp"
    tmp.write_text(json.dumps({"clips": sorted(keys)}, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(manifest_dir / EXCLUDED_FILE)


def training_entries(path: Path, root: Path | None = None) -> tuple[list[dict], list[str]]:
    """``read_manifest`` without the clips dropped in review."""
    entries, errors = read_manifest(path, root)
    manifest_dir = path.resolve().parent
    excluded = excluded_keys(manifest_dir)
    return [e for e in entries if row_key(e["audio"], manifest_dir) not in excluded], errors


def clip_entries(path: Path, root: Path | None = None) -> list[dict]:
    """Every clip of a manifest, with text or not yet: the order (index) that
    review, editing and the per-clip actions use."""
    return read_manifest(path, root, untranscribed=True)[0]


def set_text(path: Path, index: int, text: str) -> None:
    """Replace the transcript of a manifest's ``index``-th clip (clip_entries)."""
    text = text.strip()
    if not text:
        raise ValueError("A transcript can't be empty; drop the clip instead.")
    seen = -1

    def change(entry: dict) -> dict | None:
        nonlocal seen
        seen += 1
        return {**entry, "text": text} if seen == index and entry["text"] != text else None

    rewrite_manifest(path, change)
    if not 0 <= index <= seen:
        raise KeyError(f"No clip {index} in this dataset.")


def append_entries(path: Path, entries: list[dict]) -> None:
    """Add clips at the end of a manifest (atomically: a copy, then a rename)."""
    old = path.read_text(encoding="utf-8") if path.is_file() else ""
    if old and not old.endswith("\n"):
        old += "\n"
    new = "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in entries)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(old + new, encoding="utf-8", newline="\n")
    tmp.replace(path)


def set_texts(path: Path, texts: dict[str, str], root: Path | None = None) -> int:
    """Set the text of clips by key (row_key), e.g. from ASR (no .orig backup:
    filling in texts loses nothing). Returns how many changed."""
    manifest_dir = path.resolve().parent

    def change(entry: dict) -> dict | None:
        key = row_key(_resolve_audio(entry["audio"], manifest_dir, root), manifest_dir)
        text = texts.get(key)
        return {**entry, "text": text} if text is not None and text != entry["text"] else None

    return rewrite_manifest(path, change, backup=False)


def drop_keys(manifest_dir: Path, keys: set[str]) -> None:
    """Leave clips out of training, as dropping them in review does."""
    if keys:
        _write_excluded(manifest_dir, excluded_keys(manifest_dir) | keys)


def write_manifest(entries: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")  # renamed over it: a new file for read_manifest's cache
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        for entry in entries:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    tmp.replace(path)


@dataclass
class ClipRow:
    index: int  # position among the manifest's clips (clip_entries; stable ids for audio)
    file: str  # audio path as it appears relative to the manifest, or absolute
    text: str
    seconds: float | None  # None: unreadable or missing
    asr: bool  # text made by ASR (listed in asr.json)
    score: float | None = None  # alignment check (align.json); None: not checked for this text
    flags: list[str] = field(default_factory=list)
    speech: tuple[float, float] | None = None  # aligned words' span in seconds, when checked
    peaks: list[float] | None = None  # waveform outline (clip_peaks); None: unreadable
    dropped: bool = False  # dropped in review: not used for training (excluded.json)
    trim: tuple[float, float] | None = None  # what trimming would keep (trim_of), seconds


@dataclass
class ClipPage:
    total: int  # clips matching the search / filter
    rows: list[ClipRow]
    # Over the whole dataset: {"aligner", "checked", "flagged", "flags": {flag: count}}, or None.
    checks: dict | None = None
    dropped: int = 0  # clips dropped in review, in the whole dataset


def row_key(audio: str, manifest_dir: Path) -> str:
    """A clip's key in the sidecar files: its path relative to the manifest, else as is."""
    return _row_key(audio, str(manifest_dir))


@functools.lru_cache(maxsize=200_000)
def _row_key(audio: str, manifest_dir: str) -> str:
    path = Path(audio)
    return path.relative_to(manifest_dir).as_posix() if path.is_relative_to(manifest_dir) else audio


def text_key(text: str) -> str:
    """Identifies the transcript a check was made for."""
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:10]


@functools.lru_cache(maxsize=32)
def _sidecar(path: str, mtime_ns: int, size: int, file_id: int) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_sidecar(path: Path) -> dict:
    """A JSON file next to a manifest ({} if absent), cached until it changes.
    The modification time alone can miss a change (two writes within one tick
    of the filesystem's clock); sidecars are written to a temporary file and
    renamed, so each write is also a new file (a new st_ino, also on NTFS)."""
    try:
        st = path.stat()
        return _sidecar(str(path), st.st_mtime_ns, st.st_size, st.st_ino)
    except FileNotFoundError:
        return {}


@functools.lru_cache(maxsize=16)
def _review_entries(path: str, mtime_ns: int, size: int, root: str) -> tuple[tuple[str, str], ...]:
    """(absolute audio, text) per clip (clip_entries); cached until the manifest changes.

    Parsing resolves every clip's path on disk: too slow to repeat for every page.
    """
    entries = clip_entries(Path(path), Path(root) if root else None)
    return tuple((e["audio"], e["text"]) for e in entries)


def _entries_for_review(path: Path, root: Path | None) -> tuple[tuple[str, str], ...]:
    path = path.resolve()
    st = path.stat()
    return _review_entries(str(path), st.st_mtime_ns, st.st_size, str(root) if root else "")


@functools.lru_cache(maxsize=200_000)
def _info(audio: str, mtime_ns: int, size: int) -> tuple[float, int]:
    info = sf.info(audio)
    return info.duration, info.samplerate


def audio_info(audio: str) -> tuple[float, int]:
    """A clip's (duration, sample rate), cached until the file changes (trimming and
    clean-up rewrite clips in place). Raises when it is missing or unreadable."""
    st = os.stat(audio)
    return _info(audio, st.st_mtime_ns, st.st_size)


def _clip_seconds(audio: str) -> float | None:
    """A clip's duration; None when it is missing or unreadable."""
    try:
        return audio_info(audio)[0]
    except Exception:
        return None


PEAK_BINS = 120


@functools.lru_cache(maxsize=8192)
def _peaks(audio: str, mtime_ns: int, bins: int) -> tuple[float, ...] | None:
    try:
        data, _ = sf.read(audio, dtype="float32", always_2d=True)
    except Exception:
        return None
    level = np.abs(data).max(axis=1)
    edges = np.linspace(0, len(level), bins + 1).astype(int)
    return tuple(
        round(float(level[a:b].max()), 3) if b > a else 0.0 for a, b in zip(edges[:-1], edges[1:], strict=True)
    )


def clip_peaks(audio: str, bins: int = PEAK_BINS) -> list[float] | None:
    """Peak level (0..1) per equal slice of a clip, to draw its waveform; cached
    until the file changes. None when the file is missing or unreadable."""
    try:
        mtime = Path(audio).stat().st_mtime_ns
    except OSError:
        return None
    peaks = _peaks(audio, mtime, bins)
    return list(peaks) if peaks is not None else None


# A saved check -> what trimming would keep (checks.ClipCheck.trim_range); set by the caller,
# as checks.py builds on this module.
TrimOf = Callable[[dict], tuple[float, float] | None]


def read_rows(
    path: Path,
    root: Path | None = None,
    offset: int = 0,
    limit: int = 50,
    query: str = "",
    flag: str | None = None,
    worst_first: bool = False,
    trim_of: TrimOf | None = None,
    keep: frozenset[int] = frozenset(),
) -> ClipPage:
    """One page of a manifest's clips for review.

    ``query`` matches text or file name, case-insensitively. ``flag`` keeps
    clips with that check flag, "any" with any flag (both: not dropped), or
    "dropped" the clips dropped in review. ``worst_first`` orders by alignment
    score, or for ``flag`` other_speaker by voice similarity (unchecked clips last). Dropped clips don't count in the summary.
    Clips in ``keep`` are listed whatever the search and filter (just edited
    ones stay in view).
    """
    manifest_dir = path.resolve().parent
    entries = _entries_for_review(path, root)
    asr = read_sidecar(manifest_dir / ASR_FILE)
    aligned = read_sidecar(manifest_dir / ALIGN_FILE)
    checks = aligned.get("clips", {})
    excluded = excluded_keys(manifest_dir)

    def check_of(key: str, text: str) -> dict | None:
        check = checks.get(key)
        return check if check and check.get("text") == text_key(text) else None

    q = query.strip().lower()
    matches = []
    summary = {"checked": 0, "flagged": 0, "flags": {}}
    dropped_count = 0
    for i, (audio, text) in enumerate(entries):
        key = row_key(audio, manifest_dir)
        check = check_of(key, text)
        dropped = key in excluded
        dropped_count += dropped
        if check and not dropped:
            summary["checked"] += 1
            summary["flagged"] += bool(check["flags"])
            for f in check["flags"]:
                summary["flags"][f] = summary["flags"].get(f, 0) + 1
        if i in keep:  # just edited: stays in the list, flags or not
            matches.append((i, audio, text, key, check))
            continue
        if q and q not in text.lower() and q not in Path(audio).name.lower():
            continue
        if flag == "dropped" and not dropped:
            continue
        if flag and flag != "dropped" and (dropped or not check or not check["flags"]):
            continue
        if flag not in (None, "any", "dropped") and flag not in check["flags"]:
            continue
        matches.append((i, audio, text, key, check))
    if worst_first:
        # By the alignment score; for other speakers, by the voice's similarity.
        field = "speaker" if flag == "other_speaker" else "score"
        matches.sort(key=lambda m: (m[4] is None or m[4].get(field) is None, (m[4] or {}).get(field) or 0.0, m[0]))

    rows = [
        ClipRow(
            index=i,
            file=key,
            text=text,
            seconds=_clip_seconds(audio),
            asr=key in asr,
            score=check["score"] if check else None,
            flags=check["flags"] if check else [],
            speech=(check["start"], check["end"]) if check and "start" in check else None,
            peaks=clip_peaks(audio),
            dropped=key in excluded,
            trim=trim_of(check) if trim_of and check else None,
        )
        for i, audio, text, key, check in matches[offset : offset + limit]
    ]
    has_checks = summary["checked"] > 0
    checks_summary = {"aligner": aligned.get("aligner"), **summary} if has_checks else None
    return ClipPage(len(matches), rows, checks_summary, dropped_count)


DETAIL_BINS = 800


@dataclass
class ClipDetail:
    row: ClipRow  # with a finer waveform (DETAIL_BINS slices)
    aligner: str | None  # that made `words`
    words: list[list]  # [text, start, end, confidence] from the check; [] when not checked
    asr: dict | None = None  # what ASR heard (checks.compare_asr), when the check compared
    check: dict | None = None  # the clip's current check as align.json holds it


def clip_detail(path: Path, root: Path | None, index: int, trim_of: TrimOf | None = None) -> ClipDetail:
    """One clip for a closer look: a finer waveform and the checked word timings."""
    entries = _entries_for_review(path, root)
    if not 0 <= index < len(entries):
        raise KeyError(f"No clip {index} in this dataset.")
    audio, text = entries[index]
    manifest_dir = path.resolve().parent
    key = row_key(audio, manifest_dir)
    aligned = read_sidecar(manifest_dir / ALIGN_FILE)
    check = aligned.get("clips", {}).get(key)
    if check and check.get("text") != text_key(text):
        check = None  # made for an earlier transcript
    row = ClipRow(
        index=index,
        file=key,
        text=text,
        seconds=_clip_seconds(audio),
        asr=key in read_sidecar(manifest_dir / ASR_FILE),
        score=check["score"] if check else None,
        flags=check["flags"] if check else [],
        speech=(check["start"], check["end"]) if check and "start" in check else None,
        peaks=clip_peaks(audio, DETAIL_BINS),
        dropped=key in excluded_keys(manifest_dir),
        trim=trim_of(check) if trim_of and check else None,
    )
    return ClipDetail(
        row,
        aligned.get("aligner") if check else None,
        check.get("words", []) if check else [],
        check.get("asr") if check else None,
        check,
    )


def clip_audio(path: Path, root: Path | None, index: int) -> Path:
    """The audio file of a manifest's ``index``-th clip (clip_entries)."""
    entries = _entries_for_review(path, root)
    if not 0 <= index < len(entries) or not Path(entries[index][0]).is_file():
        raise KeyError(f"No clip {index} in this dataset.")
    return Path(entries[index][0])


def split_holdout(entries: list[dict], count: int, seed: int = 0) -> tuple[list[dict], list[dict]]:
    """Move ``count`` reproducibly chosen entries into a validation set."""
    count = min(count, len(entries) - 1)
    if count <= 0:
        return entries, []
    held = set(random.Random(seed).sample(range(len(entries)), count))
    train = [e for i, e in enumerate(entries) if i not in held]
    val = [e for i, e in enumerate(entries) if i in held]
    return train, val


@dataclass
class DatasetReport:
    samples: int = 0  # well-formed lines (dropped clips not counted)
    dropped: int = 0  # clips dropped in review: not in training, nor in the numbers below
    untranscribed: int = 0  # clips without text yet (not dropped): not in training, nor below
    short_clips: int = 0  # shorter than SHORT_CLIP_S
    long_clips: int = 0  # longer than LONG_CLIP_S: may run out of memory in training
    valid: int = 0  # well-formed lines whose audio is readable
    total_seconds: float = 0.0
    min_seconds: float | None = None
    median_seconds: float | None = None
    max_seconds: float | None = None
    # Training resamples to the model rate, so mixed rates are fine.
    sample_rates: dict[int, int] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _capped(messages: list[str], total: int, what: str) -> list[str]:
    if total > len(messages):
        messages.append(f"... and {total - len(messages)} more {what}")
    return messages


def inspect(path: Path, root: Path | None = None) -> DatasetReport:
    manifest_dir = path.resolve().parent
    clips, line_errors = read_manifest(path, root, untranscribed=True)
    excluded = excluded_keys(manifest_dir)
    kept = [e for e in clips if row_key(e["audio"], manifest_dir) not in excluded]
    entries = [e for e in kept if e["text"]]  # what training uses (training_entries)
    report = DatasetReport(
        samples=len(entries),
        dropped=sum(bool(e["text"]) for e in clips) - len(entries),
        untranscribed=len(kept) - len(entries),
    )
    durations: list[float] = []
    rates: Counter[int] = Counter()
    # Malformed lines are left out of a run's manifest copy, so they only warn;
    # unreadable audio would crash training mid-epoch.
    errors: list[str] = []
    error_count = 0
    short = long = 0

    for entry in entries:
        try:
            seconds, rate = audio_info(entry["audio"])
        except Exception as e:
            error_count += 1
            if len(errors) < MAX_REPORTED:
                reason = "file not found" if not Path(entry["audio"]).is_file() else str(e)
                errors.append(f"{entry['audio']}: {reason}")
            continue
        durations.append(seconds)
        rates[rate] += 1
        short += seconds < SHORT_CLIP_S
        long += seconds > LONG_CLIP_S

    report.valid = len(durations)
    report.errors = _capped(errors, error_count, "errors")
    report.warnings = _capped([f"Skipped: {e}" for e in line_errors[:MAX_REPORTED]], len(line_errors), "skipped lines")
    report.short_clips, report.long_clips = short, long
    if durations:
        report.total_seconds = sum(durations)
        report.min_seconds = min(durations)
        report.median_seconds = statistics.median(durations)
        report.max_seconds = max(durations)
    report.sample_rates = dict(sorted(rates.items()))
    return report
