# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Prepare a run-local view of a Studio SO-101 recording before native SFT."""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

import gr00t_lerobot_v3 as v3
import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

ROLES = ("front", "wrist")
GROUPS = {"single_arm": {"start": 0, "end": 5}, "gripper": {"start": 5, "end": 6}}
LANGUAGE = "human.task_description"
_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
_COLUMNS = {"state": "observation.state", "action": "action"}
_PREFIX = "observation.images."
_BATCH = 32
_HWC = 3
_RGB = 3


def _mapping(root: Path, features: dict[str, Any], choices: dict[str, str | None]) -> dict[str, Any]:
    path = root / "meta" / "modality.json"
    existing = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    if path.exists() and not isinstance(existing, dict):
        msg = "Expected a JSON object in meta/modality.json."
        raise ValueError(msg)
    mapping = (
        existing
        if existing is not None
        else {
            **dict.fromkeys(_COLUMNS, GROUPS),
            "annotation": {LANGUAGE: {"original_key": "task_index"}},
            "video": {},
        }
    )
    for kind, column in _COLUMNS.items():
        spec = features.get(column, {})
        names = spec.get("names") or []
        if spec.get("shape") != [len(_JOINTS)] or [name.removesuffix(".pos") for name in names] != _JOINTS:
            msg = (
                f"Check {column}: expected {_JOINTS} in order, got {names}. "
                "Use a custom --modality-config-path for other layouts."
            )
            raise ValueError(msg)
        for group, bounds in GROUPS.items():
            entry = mapping.get(kind, {}).get(group, {})
            if entry.get("original_key", column) != column or any(entry.get(k) != v for k, v in bounds.items()):
                msg = f"Existing modality.json conflicts with {kind}.{group}; use the matching --modality-config-path."
                raise ValueError(msg)
    if mapping.get("annotation", {}).get(LANGUAGE, {}).get("original_key") != "task_index":
        msg = f"Expected annotation.{LANGUAGE} to reference task_index."
        raise ValueError(msg)
    _check_cameras(mapping, features, choices, existing=existing is not None)
    if set(mapping["video"]) != set(ROLES) or any(set(mapping[k]) != set(GROUPS) for k in _COLUMNS):
        msg = "Existing modality.json uses other groups; pass its matching --modality-config-path instead."
        raise ValueError(msg)
    return mapping


def _check_cameras(
    mapping: dict[str, Any],
    features: dict[str, Any],
    choices: dict[str, str | None],
    *,
    existing: bool,
) -> None:
    cameras = [
        key.removeprefix(_PREFIX)
        for key, spec in features.items()
        if key.startswith(_PREFIX) and spec["dtype"] == "video"
    ]
    selected = set()
    for role, choice in choices.items():
        matches = [name for name in cameras if name.lower().replace("_", "") in {role, role + "camera", role + "cam"}]
        if existing:
            entry = mapping.get("video", {}).get(role)
            name = entry.get("original_key", _PREFIX + role).removeprefix(_PREFIX) if entry is not None else None
        else:
            name = choice or (matches[0] if len(matches) == 1 else None)
        if name not in cameras or name in selected or (choice and choice != name) or not re.fullmatch(r"[\w.-]+", name):
            msg = (
                f"Cannot resolve distinct {role} camera. Choose --so101-front NAME --so101-wrist NAME "
                f"from {cameras}; choices must agree with existing modality.json."
            )
            raise ValueError(msg)
        selected.add(name)
        camera = features[_PREFIX + name]
        shape = camera.get("shape", [])
        if len(shape) != _HWC or shape[-1] != _RGB or camera.get("info", {}).get("is_depth_map"):
            msg = f"Expected an RGB camera for {role}, got {name}."
            raise ValueError(msg)
        if not existing:
            mapping["video"][role] = {"original_key": _PREFIX + name}
        elif entry.get("original_key", _PREFIX + role) != _PREFIX + name:
            msg = f"Expected observation.images.* for {role}."
            raise ValueError(msg)


def _decode(path: Path, count: int, fps: float, shape: list[int], cancel: Callable[[], None]) -> None:
    from torchcodec.decoders import VideoDecoder

    decoder = VideoDecoder(str(path), device="cpu", dimension_order="NHWC", num_ffmpeg_threads=0)
    if len(decoder) != count:
        msg = f"{path.name}: expected {count} frames, found {len(decoder)}."
        raise ValueError(msg)
    for start in range(0, count, _BATCH):
        cancel()
        indices = range(start, min(start + _BATCH, count))
        batch = decoder.get_frames_at(indices=list(indices))
        if list(batch.data.shape) != [len(indices), *shape] or not np.allclose(
            batch.pts_seconds.numpy() * fps,
            indices,
            rtol=0,
            atol=v3._FRAME_TOLERANCE,
        ):
            msg = f"{path.name}: RGB shape or video timestamp mismatch from frame {start}."
            raise ValueError(msg)


def _tasks(root: Path, count: int) -> dict[int, str]:
    table = pd.read_parquet(root / "meta" / "tasks.parquet")
    texts = table.get("task", table.index)
    if (
        table.empty
        or len(table) != count
        or not table["task_index"].is_unique
        or not pd.api.types.is_integer_dtype(table["task_index"])
        or any(not isinstance(t, str) or not t.strip() for t in texts)
    ):
        msg = "Expected one nonempty instruction per task_index in meta/tasks.parquet."
        raise ValueError(msg)
    return dict(zip(table["task_index"], texts, strict=True))


def _validate_rows(rows: pd.DataFrame, episode: dict[str, Any], tasks: dict[int, str], fps: float) -> None:
    index = episode["episode_index"]
    length = episode["length"]
    frames = np.arange(length)
    if (
        len(rows) != length
        or not np.array_equal(rows["frame_index"], frames)
        or not np.array_equal(rows["index"], frames + episode["dataset_from_index"])
        or not np.allclose(rows["timestamp"] * fps, frames, rtol=0, atol=v3._FRAME_TOLERANCE)
    ):
        msg = f"Episode {index}: inconsistent row count, indices or timestamps."
        raise ValueError(msg)
    language = rows["task_index"].map(tasks)
    if language.isna().any() or set(language) != set(episode["tasks"]):
        msg = f"Episode {index}: task_index does not match episode instructions."
        raise ValueError(msg)
    for column in _COLUMNS.values():
        values = np.stack(rows[column])
        if values.shape != (length, len(_JOINTS)) or not np.isfinite(values).all():
            msg = f"Episode {index}: invalid {column} vector."
            raise ValueError(msg)


def _validate(root: Path, info: dict[str, Any], mapping: dict[str, Any], cancel: Callable[[], None]) -> None:
    fps = info["fps"]
    episodes = v3.read_episodes(root)
    tasks = _tasks(root, info["total_tasks"])
    if not episodes or len(episodes) != info["total_episodes"] or not math.isfinite(fps) or fps <= 0:
        msg = "Invalid episode count or frame rate."
        raise ValueError(msg)
    ends: dict[Path, int] = {}
    shapes: dict[Path, list[int]] = {}
    offset = 0
    for index, episode in enumerate(episodes):
        cancel()
        length = episode["length"]
        if (
            episode["episode_index"] != index
            or length <= 0
            or episode["dataset_from_index"] != offset
            or episode["dataset_to_index"] != offset + length
        ):
            msg = f"Episode {index}: inconsistent episode boundaries."
            raise ValueError(msg)
        _validate_rows(v3.read_episode_rows(root, info["data_path"], episode), episode, tasks, fps)
        offset += length
        for role in ROLES:
            key = mapping["video"][role].get("original_key", _PREFIX + role)
            path, positions = v3.frame_indices(root, info["video_path"], episode, key, np.array([0]), fps)
            end = ends.get(path, 0) + length
            if positions[0] != end - length or not math.isclose(
                episode[f"videos/{key}/to_timestamp"] * fps,
                end,
                abs_tol=v3._FRAME_TOLERANCE,
            ):
                msg = f"Episode {index}: {key} video interval does not match rows."
                raise ValueError(msg)
            ends[path] = end
            shapes[path] = info["features"][key]["shape"]
    if offset != info["total_frames"]:
        msg = "Episode lengths disagree with total_frames."
        raise ValueError(msg)
    for path, count in ends.items():
        _decode(path, count, fps, shapes[path], cancel)


def _create_view(root: Path, output: Path, mapping: dict[str, Any]) -> Path:
    output.mkdir(parents=True, exist_ok=True)
    view = Path(tempfile.mkdtemp(prefix="so101-", dir=output))
    # GR00T writes normalization statistics. Keep those private to this run.
    (view / "meta").mkdir()
    for name in ("info.json", "stats.json", "tasks.parquet", "modality.json"):
        source = root / "meta" / name
        if source.is_file():
            shutil.copyfile(source, view / "meta" / name)
    (view / "meta" / "episodes").symlink_to(root / "meta" / "episodes", target_is_directory=True)
    for folder in ("data", "videos"):
        (view / folder).symlink_to(root / folder, target_is_directory=True)
    modality = view / "meta" / "modality.json"
    if not modality.exists():
        modality.write_text(json.dumps(mapping, indent=2), encoding="utf-8")
    return view


def prepare_training(argv: Sequence[str], cancel: Callable[[], None]) -> list[str]:
    """Consume Studio options and pass a validated dataset to NVIDIA's launcher.

    Returns:
        Native CLI arguments with a persistent view for later export.

    Raises:
        ValueError: If the recording or confirmations do not match the preset.
    """
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    for flag in ("dataset-path", "output-dir", "embodiment-tag", "modality-config-path"):
        parser.add_argument("--" + flag, "--" + flag.replace("-", "_"))
    for flag in ("actions", *ROLES):
        parser.add_argument("--so101-" + flag)
    args, remaining = parser.parse_known_args(argv)
    explicit = any(token.startswith("--so101-") for token in argv)
    if not explicit and (not args.dataset_path or not (Path(args.dataset_path) / "meta" / "info.json").is_file()):
        return list(argv)
    if not args.dataset_path or (args.embodiment_tag or "").upper() != "NEW_EMBODIMENT" or args.modality_config_path:
        msg = "Use --dataset-path and --embodiment-tag NEW_EMBODIMENT without --modality-config-path for Studio SO-101."
        raise ValueError(msg)
    root = Path(args.dataset_path).expanduser().resolve()
    info = v3.read_info(root)
    robot = re.sub(r"[_-]", "", str(info.get("robot_type", "")).lower())
    if robot not in {"so101", "so101follower"} or not info["codebase_version"].startswith("v3."):
        if not explicit:
            return list(argv)
        msg = "Expected a Studio SO-101 follower LeRobot v3 recording."
        raise ValueError(msg)
    if args.so101_actions != "absolute":
        msg = (
            "Confirm recorded targets with --so101-actions absolute (Studio: so101_actions). "
            "Do not use this preset for recorded deltas; provide a custom --modality-config-path instead."
        )
        raise ValueError(msg)
    if (
        info["data_path"] != "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
        or info["video_path"] != "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
    ):
        msg = "Expected Studio v3 data and video path templates."
        raise ValueError(msg)
    mapping = _mapping(root, info["features"], {"front": args.so101_front, "wrist": args.so101_wrist})
    output = Path(args.output_dir or "./outputs").expanduser().resolve()
    if output.is_relative_to(root):
        msg = "Choose --output-dir outside the recording."
        raise ValueError(msg)
    _validate(root, info, mapping, cancel)
    view = _create_view(root, output, mapping)
    return [
        *remaining,
        "--dataset-path",
        str(view),
        "--output-dir",
        str(output),
        "--embodiment-tag",
        "NEW_EMBODIMENT",
        "--modality-config-path",
        str(Path(__file__).with_name("studio_so101_config.py")),
    ]
