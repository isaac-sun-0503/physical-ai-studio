# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Studio recording preparation in the isolated GR00T worker."""

from __future__ import annotations

import importlib
import json
import operator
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
_EXAMPLE = Path(__file__).parents[1] / "examples" / "so101"
_CAMERAS = ("observation.images.frontcamera", "observation.images.wristcamera")
_NAMES = ["shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos", "wrist_flex.pos", "wrist_roll.pos", "gripper.pos"]


@pytest.fixture
def studio(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(_WORKER))
    return importlib.import_module("gr00t_studio")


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
            "task_index": {"dtype": "int64", "shape": [1]},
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
        "--embodiment-mapping",
        str(_EXAMPLE / "embodiment.json"),
        "--modality-mapping",
        str(_EXAMPLE / "modality.json"),
        "--max-steps",
        "1",
    ]


@pytest.fixture
def native(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    decoded = []
    configs = []
    monkeypatch.setitem(
        sys.modules,
        "gr00t.configs.data.embodiment_configs",
        SimpleNamespace(
            register_modality_config=lambda config, embodiment_tag: configs.append((config, embodiment_tag)),
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "gr00t.data.embodiment_tags",
        SimpleNamespace(
            EmbodimentTag=SimpleNamespace(NEW_EMBODIMENT="new_embodiment"),
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "gr00t.data.types",
        SimpleNamespace(
            ModalityConfig=SimpleNamespace,
            ActionConfig=SimpleNamespace,
            ActionRepresentation=str,
            ActionType=SimpleNamespace(NON_EEF="non_eef"),
            ActionFormat=SimpleNamespace(DEFAULT="default"),
        ),
    )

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
    return SimpleNamespace(decoded=decoded, configs=configs)


def test_native_arguments_and_private_mapping(recording: Path, studio: ModuleType, native: SimpleNamespace) -> None:
    source = recording / "meta" / "modality.json"
    args = studio.prepare_training(_args(recording), lambda: None)
    assert not source.exists()
    assert native.decoded == list(_CAMERAS)
    assert "--embodiment-mapping" not in args
    assert "--modality-mapping" not in args
    assert "--max-steps" in args
    config, tag = native.configs[0]
    assert tag == "new_embodiment"
    assert config["action"].delta_indices == list(range(16))
    assert [c.rep for c in config["action"].action_configs] == ["relative", "absolute"]
    assert config["language"].modality_keys == ["annotation.human.task_description"]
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
    args = studio.prepare_training(_args(recording), lambda: None)
    view = Path(args[args.index("--dataset-path") + 1])
    assert (view / "meta" / "modality.json").read_text(encoding="utf-8") == original
    mapping["action"]["gripper"]["start"] = 4
    source.write_text(json.dumps(mapping), encoding="utf-8")
    with pytest.raises(ValueError, match=r"action\.gripper"):
        studio.prepare_training(_args(recording), lambda: None)


def test_reuse_control_contract_with_different_columns_and_cameras(
    recording: Path,
    studio: ModuleType,
    native: SimpleNamespace,
) -> None:
    info = studio.v3.read_info(recording)
    bindings = json.loads((_EXAMPLE / "modality.json").read_text(encoding="utf-8"))
    renames = {"action": "targets", "observation.state": "angles", "task_index": "goal_id"}
    for old, new in renames.items():
        info["features"][new] = info["features"].pop(old)
    info["features"]["angles"]["names"][0] = "base.pos"
    bindings["state"].update(column="angles", aliases={"shoulder_pan": "base"})
    bindings["action"]["column"] = "targets"
    bindings["language"] = "goal_id"
    bindings["video"] = {"overhead": _CAMERAS[0]}
    (recording / "meta" / "info.json").write_text(json.dumps(info), encoding="utf-8")
    path = recording / "data" / "chunk-000" / "file-000.parquet"
    pd.read_parquet(path).rename(columns=renames).to_parquet(path)
    custom = recording.parent / "capture.json"
    custom.write_text(json.dumps(bindings), encoding="utf-8")
    argv = _args(recording)
    argv[argv.index("--modality-mapping") + 1] = str(custom)
    args = studio.prepare_training(argv, lambda: None)
    view = Path(args[args.index("--dataset-path") + 1])
    result = json.loads((view / "meta" / "modality.json").read_text(encoding="utf-8"))
    assert result["state"]["single_arm"]["original_key"] == "angles"
    assert result["action"]["gripper"]["original_key"] == "targets"
    assert result["annotation"]["human.task_description"]["original_key"] == "goal_id"
    assert native.configs[0][0]["video"].modality_keys == ["overhead"]
    assert native.decoded == [_CAMERAS[0]]


def test_other_joint_robot_via_data(recording: Path, studio: ModuleType, native: SimpleNamespace) -> None:
    info = studio.v3.read_info(recording)
    info["robot_type"] = "fixture"
    for column in ("action", "observation.state"):
        info["features"][column].update(names=["a", "b"], shape=[2])
    (recording / "meta" / "info.json").write_text(json.dumps(info), encoding="utf-8")
    path = recording / "data" / "chunk-000" / "file-000.parquet"
    rows = pd.read_parquet(path)
    for column in ("action", "observation.state"):
        rows[column] = rows[column].map(operator.itemgetter(slice(2)))
    rows.to_parquet(path)
    control = {
        "robot_type": "fixture",
        "horizon": 2,
        "groups": {"axis": {"joints": ["a", "b"], "representation": "absolute"}},
    }
    fields = {
        "state": {"column": "observation.state", "starts": {"axis": 0}},
        "action": {"column": "action", "starts": {"axis": 0}},
        "recorded_actions": "absolute",
        "language": "task_index",
        "video": {"scene": _CAMERAS[1]},
    }
    argv = _args(recording)
    for name, content in (("embodiment", control), ("modality", fields)):
        file = recording.parent / f"{name}.json"
        file.write_text(json.dumps(content), encoding="utf-8")
        argv[argv.index(f"--{name}-mapping") + 1] = str(file)
    args = studio.prepare_training(argv, lambda: None)
    view = Path(args[args.index("--dataset-path") + 1])
    result = json.loads((view / "meta" / "modality.json").read_text(encoding="utf-8"))
    assert result["action"] == {"axis": {"start": 0, "end": 2}}
    config = native.configs[0][0]
    assert config["action"].delta_indices == [0, 1]
    assert config["state"].modality_keys == ["axis"]
    assert config["action"].action_configs[0].rep == "absolute"


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("recorded_actions", "delta", "absolute"),
        ("video", {"left": _CAMERAS[0], "right": _CAMERAS[0]}, "distinct camera"),
        ("language", "index", "task-index"),
        ("action", {"column": "action", "starts": {"single_arm": 0, "gripper": 4}}, "overlap"),
        ("state", {"column": "observation.state", "starts": {"single_arm": 0}}, "each state group"),
    ],
)
def test_invalid_binding(recording: Path, studio: ModuleType, field: str, value: object, error: str) -> None:
    fields = json.loads((_EXAMPLE / "modality.json").read_text(encoding="utf-8"))
    fields[field] = value
    file = recording.parent / "bad.json"
    file.write_text(json.dumps(fields), encoding="utf-8")
    argv = _args(recording)
    argv[argv.index("--modality-mapping") + 1] = str(file)
    with pytest.raises(ValueError, match=error):
        studio.prepare_training(argv, lambda: None)


def test_requires_pair_and_joint_order(recording: Path, studio: ModuleType) -> None:
    with pytest.raises(ValueError, match="Supply both"):
        studio.prepare_training(_args(recording)[:-4], lambda: None)
    with pytest.raises(ValueError, match="without --modality-config-path"):
        studio.prepare_training([*_args(recording), "--modality-config-path", "custom.py"], lambda: None)
    info = studio.v3.read_info(recording)
    info["features"]["action"]["names"].reverse()
    (recording / "meta" / "info.json").write_text(json.dumps(info), encoding="utf-8")
    with pytest.raises(ValueError, match="Check action"):
        studio.prepare_training(_args(recording), lambda: None)


def test_shifted_video_pts_rejected(recording: Path, studio: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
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
        studio.prepare_training(_args(recording), lambda: None)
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
def test_misalignment_stops_before_launch(recording: Path, studio: ModuleType, column: str, error: str) -> None:
    folder = recording / "data"
    if column == "video":
        folder = recording / "meta" / "episodes"
        column = f"videos/{_CAMERAS[1]}/from_timestamp"
    path = folder / "chunk-000" / "file-000.parquet"
    rows = pd.read_parquet(path)
    rows.loc[1, column] = 1 if column == "task_index" else 9
    rows.to_parquet(path)
    with pytest.raises(ValueError, match=error):
        studio.prepare_training(_args(recording), lambda: None)
    assert not (recording.parent / "run").exists()
