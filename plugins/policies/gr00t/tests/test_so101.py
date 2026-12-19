# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Studio recording preparation in the isolated GR00T worker."""

from __future__ import annotations

import importlib
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest

if TYPE_CHECKING:
    from types import ModuleType

_WORKER = Path(__file__).parents[1] / "src" / "physicalai_gr00t_policy_plugin" / "worker"
_CAMERAS = ("observation.images.frontcamera", "observation.images.wristcamera")
_NAMES = ["shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos", "wrist_flex.pos", "wrist_roll.pos", "gripper.pos"]


@pytest.fixture
def preset(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(_WORKER))
    return importlib.import_module("gr00t_so101")


@pytest.fixture
def recording(tmp_path: Path) -> Path:
    root = tmp_path / "recording"
    meta = root / "meta"
    episodes = meta / "episodes" / "chunk-000"
    episodes.mkdir(parents=True)
    data = root / "data" / "chunk-000"
    data.mkdir(parents=True)
    vector = {"dtype": "float32", "names": _NAMES, "shape": [6]}
    info = {
        "robot_type": "SO101_Follower",
        "codebase_version": "v3.0",
        "fps": 30,
        "total_frames": 4,
        "total_episodes": 2,
        "total_tasks": 2,
        "features": {
            "observation.state": vector,
            "action": vector,
            **{key: {"dtype": "video", "shape": [8, 8, 3]} for key in _CAMERAS},
        },
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
    }
    (meta / "info.json").write_text(json.dumps(info), encoding="utf-8")
    pd.DataFrame({"task_index": [1, 0]}, index=["place", "pick"]).to_parquet(meta / "tasks.parquet")
    table = pd.DataFrame({
        "episode_index": [0, 1],
        "tasks": [["pick"], ["place"]],
        "length": [2, 2],
        "dataset_from_index": [0, 2],
        "dataset_to_index": [2, 4],
        "data/chunk_index": 0,
        "data/file_index": 0,
    })
    for key in _CAMERAS:
        (root / "videos" / key / "chunk-000").mkdir(parents=True)
        table[f"videos/{key}/chunk_index"] = 0
        table[f"videos/{key}/file_index"] = 0
        table[f"videos/{key}/from_timestamp"] = [0, 2 / 30]
        table[f"videos/{key}/to_timestamp"] = [2 / 30, 4 / 30]
    table.to_parquet(episodes / "file-000.parquet")
    pd.DataFrame({
        "episode_index": [0, 0, 1, 1],
        "task_index": [0, 0, 1, 1],
        "frame_index": [0, 1, 0, 1],
        "index": range(4),
        "timestamp": [0, 1 / 30] * 2,
        "observation.state": [np.arange(6)] * 4,
        "action": [np.arange(6) + 1] * 4,
    }).to_parquet(data / "file-000.parquet")
    return root


def _args(root: Path) -> list[str]:
    return [
        "--dataset-path",
        str(root),
        "--output-dir",
        str(root.parent / "run"),
        "--embodiment-tag",
        "NEW_EMBODIMENT",
        "--so101-actions",
        "absolute",
        "--max-steps",
        "1",
    ]


def test_native_arguments_and_private_mapping(
    recording: Path,
    preset: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    decoded = []

    class VideoDecoder:
        def __init__(self, path: str, **_kwargs: object) -> None:
            decoded.append(Path(path).parents[1].name)

        def __len__(self) -> int:
            return 4

        @staticmethod
        def get_frames_at(indices: list[int]) -> SimpleNamespace:
            assert indices == [0, 1, 2, 3]
            return SimpleNamespace(
                data=np.zeros((4, 8, 8, 3)),
                pts_seconds=SimpleNamespace(numpy=lambda: np.arange(4) / 30),
            )

    monkeypatch.setitem(sys.modules, "torchcodec.decoders", SimpleNamespace(VideoDecoder=VideoDecoder))
    if sys.platform == "win32":
        # Windows CI lacks the symlink privilege. Copy only the tiny test fixture.
        monkeypatch.setattr(Path, "symlink_to", lambda self, target, **_kw: shutil.copytree(target, self))
    source = recording / "meta" / "modality.json"
    args = preset.prepare_training(_args(recording), lambda: None)
    assert not source.exists()
    assert decoded == list(_CAMERAS)
    assert "--so101-actions" not in args
    assert "--max-steps" in args
    assert Path(args[args.index("--modality-config-path") + 1]).is_file()
    view = Path(args[args.index("--dataset-path") + 1])
    mapping = json.loads((view / "meta" / "modality.json").read_text(encoding="utf-8"))
    assert mapping["video"] == {"front": {"original_key": _CAMERAS[0]}, "wrist": {"original_key": _CAMERAS[1]}}
    assert (
        mapping["state"]
        == mapping["action"]
        == {"single_arm": {"start": 0, "end": 5}, "gripper": {"start": 5, "end": 6}}
    )
    assert mapping["annotation"]["human.task_description"]["original_key"] == "task_index"
    original = json.dumps(mapping, indent=4)
    source.write_text(original, encoding="utf-8")
    args = preset.prepare_training(_args(recording), lambda: None)
    view = Path(args[args.index("--dataset-path") + 1])
    assert (view / "meta" / "modality.json").read_text(encoding="utf-8") == original
    mapping["action"]["gripper"]["start"] = 4
    source.write_text(json.dumps(mapping), encoding="utf-8")
    with pytest.raises(ValueError, match=r"action\.gripper"):
        preset.prepare_training(_args(recording), lambda: None)


def test_requires_confirmation_and_order(recording: Path, preset: ModuleType) -> None:
    with pytest.raises(ValueError, match="--so101-actions absolute"):
        preset.prepare_training(_args(recording)[:-4], lambda: None)
    features = preset.v3.read_info(recording)["features"]
    features["observation.images.table"] = features.pop(_CAMERAS[0])
    with pytest.raises(ValueError, match=r"--so101-front.*table"):
        preset._mapping(recording, features, {"front": None, "wrist": None})
    choices = {"front": "table", "wrist": None}
    assert preset._mapping(recording, features, choices)["video"]["front"]["original_key"] == "observation.images.table"
    features["action"]["names"].reverse()
    with pytest.raises(ValueError, match="Check action"):
        preset._mapping(recording, features, choices)


def test_shifted_video_pts_rejected(recording: Path, preset: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    class ShiftedDecoder:
        def __len__(self) -> int:
            return 4

        @staticmethod
        def get_frames_at(indices: list[int]) -> SimpleNamespace:
            return SimpleNamespace(
                data=np.zeros((4, 8, 8, 3)),
                pts_seconds=SimpleNamespace(numpy=lambda: (np.array(indices) + 1) / 30),
            )

    monkeypatch.setitem(
        sys.modules,
        "torchcodec.decoders",
        SimpleNamespace(VideoDecoder=lambda *_a, **_kw: ShiftedDecoder()),
    )
    with pytest.raises(ValueError, match="video timestamp mismatch"):
        preset.prepare_training(_args(recording), lambda: None)
    assert not (recording.parent / "run").exists()


@pytest.mark.parametrize(
    ("column", "error"),
    [
        ("timestamp", "timestamps"),
        ("task_index", "task_index"),
        ("frame_index", "indices"),
        ("video", "video interval"),
    ],
)
def test_misalignment_stops_before_launch(recording: Path, preset: ModuleType, column: str, error: str) -> None:
    folder = recording / "data"
    if column == "video":
        folder = recording / "meta" / "episodes"
        column = f"videos/{_CAMERAS[1]}/from_timestamp"
    path = folder / "chunk-000" / "file-000.parquet"
    rows = pd.read_parquet(path)
    rows.loc[1, column] = 1 if column == "task_index" else 9
    rows.to_parquet(path)
    with pytest.raises(ValueError, match=error):
        preset.prepare_training(_args(recording), lambda: None)
    assert not (recording.parent / "run").exists()
