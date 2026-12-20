# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Pair joint-space control semantics with the columns of one LeRobot recording."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt, PositiveInt

Name = Annotated[str, Field(pattern=r"^[a-zA-Z0-9_-]+$")]
Column = Annotated[str, Field(pattern=r"^[a-zA-Z0-9_-]+(?:\.[a-zA-Z0-9_-]+)*$")]
_DEFAULTS = {"state": "observation.state", "action": "action"}
_HWC = 3
_RGB = 3
_LANGUAGE = "human.task_description"


class _Mapping(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class ControlGroup(_Mapping):
    """Ordered joint identities and the representation learned from absolute targets."""

    joints: list[Name] = Field(min_length=1)
    representation: Literal["relative", "absolute"]


class Embodiment(_Mapping):
    """Reusable control contract, independent of dataset columns and cameras."""

    robot_type: str = Field(min_length=1)
    groups: dict[Name, ControlGroup] = Field(min_length=1)
    horizon: PositiveInt


class VectorBinding(_Mapping):
    """One flat Runtime vector, with contiguous slices located by group name."""

    column: Column
    starts: dict[Name, NonNegativeInt]
    aliases: dict[Name, Column] = Field(default_factory=dict)


class Modalities(_Mapping):
    """Source-specific fields, including explicit confirmation of recorded target semantics."""

    state: VectorBinding
    action: VectorBinding
    recorded_actions: Literal["absolute"]
    video: dict[Name, Column] = Field(min_length=1)
    language: Column


def _slices(
    embodiment: Embodiment,
    binding: VectorBinding,
    kind: str,
    features: dict[str, Any],
) -> dict[str, Any]:
    joints = [joint for group in embodiment.groups.values() for joint in group.joints]
    spec = features.get(binding.column, {})
    names = spec.get("names")
    if len(set(joints)) != len(joints) or set(binding.aliases) - set(joints):
        msg = f"Duplicate joint or unknown {kind} joint alias."
        raise ValueError(msg)
    if set(binding.starts) != set(embodiment.groups):
        msg = f"Bind each {kind} group exactly once: {list(embodiment.groups)}."
        raise ValueError(msg)
    if (
        spec.get("shape") != [len(joints)]
        or spec.get("dtype") not in {"float32", "float64"}
        or not isinstance(names, list)
        or len(names) != len(joints)
        or not all(isinstance(n, str) for n in names)
    ):
        msg = f"Check {binding.column}: expected a named floating-point vector of width {len(joints)}."
        raise ValueError(msg)
    normalized = [name.removesuffix(".pos") for name in names]
    if len(set(normalized)) != len(joints):
        msg = f"Ambiguous joint names in {binding.column}."
        raise ValueError(msg)
    result: dict[str, Any] = {}
    occupied: set[int] = set()
    for key, group in embodiment.groups.items():
        start = binding.starts[key]
        end = start + len(group.joints)
        expected = [binding.aliases.get(j, j).removesuffix(".pos") for j in group.joints]
        if end > len(joints) or occupied.intersection(range(start, end)) or normalized[start:end] != expected:
            msg = f"Check {binding.column}: expected {expected} at [{start}:{end}] without overlap; got {names}."
            raise ValueError(msg)
        occupied.update(range(start, end))
        result[key] = {"start": start, "end": end}
        if binding.column != _DEFAULTS[kind]:
            result[key]["original_key"] = binding.column
    return result


def compile_mapping(embodiment: Embodiment, bindings: Modalities, info: dict[str, Any]) -> dict[str, Any]:
    """Compile the dataset side of the contract.

    Returns:
        Native modality.json content, also consumed by Runtime export.

    Raises:
        ValueError: If the pairing is inconsistent or ambiguous.
    """
    if info.get("robot_type") != embodiment.robot_type:
        msg = f"Expected recording robot_type {embodiment.robot_type!r}, got {info.get('robot_type')!r}."
        raise ValueError(msg)
    features = info["features"]
    columns = (bindings.state.column, bindings.action.column, bindings.language)
    if len(set(columns)) != len(columns):
        msg = "State, action and language must reference distinct columns."
        raise ValueError(msg)
    language = features.get(bindings.language, {})
    if (
        bindings.language in {"episode_index", "frame_index", "index", "timestamp"}
        or language.get("dtype") not in {"int32", "int64"}
        or language.get("shape") != [1]
    ):
        msg = f"Expected an integer task-index feature for language, got {bindings.language}."
        raise ValueError(msg)
    if len(set(bindings.video.values())) != len(bindings.video):
        msg = "Each video role needs a distinct camera."
        raise ValueError(msg)
    for role, key in bindings.video.items():
        camera = features.get(key, {})
        shape = camera.get("shape", [])
        if (
            not key.startswith("observation.images.")
            or camera.get("dtype") != "video"
            or len(shape) != _HWC
            or shape[-1] != _RGB
            or camera.get("info", {}).get("is_depth_map")
        ):
            msg = f"Expected a recorded RGB camera for {role}, got {key}."
            raise ValueError(msg)
    return {
        "state": _slices(embodiment, bindings.state, "state", features),
        "action": _slices(embodiment, bindings.action, "action", features),
        "video": {role: {"original_key": key} for role, key in bindings.video.items()},
        "annotation": {_LANGUAGE: {"original_key": bindings.language}},
    }


def check_existing(existing: dict[str, Any], expected: dict[str, Any]) -> None:
    """Reject conflicting mappings rather than overwriting a user file.

    Raises:
        ValueError: If an existing binding would change the training contract.
    """
    for kind, groups in expected.items():
        entries = existing.get(kind)
        if not isinstance(entries, dict) or (kind != "annotation" and entries.keys() != groups.keys()):
            msg = f"Existing modality.json has incompatible {kind} groups."
            raise ValueError(msg)
        for key, required in groups.items():
            entry = entries.get(key)
            default = _DEFAULTS.get(kind, f"observation.images.{key}" if kind == "video" else None)
            if (
                not isinstance(entry, dict)
                or entry.get("original_key", default) != required.get("original_key", default)
                or any(
                    entry.get(k) != v or type(entry.get(k)) is not int
                    for k, v in required.items()
                    if k != "original_key"
                )
            ):
                msg = f"Existing modality.json conflicts with {kind}.{key}; use matching bindings or a custom config."
                raise ValueError(msg)


def register(embodiment: Embodiment, bindings: Modalities) -> None:
    """Register the paired native config in the single-process NVIDIA worker."""
    from gr00t.configs.data.embodiment_configs import register_modality_config
    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.data.types import ActionConfig, ActionFormat, ActionRepresentation, ActionType, ModalityConfig

    register_modality_config(
        {
            "video": ModalityConfig(delta_indices=[0], modality_keys=list(bindings.video)),
            "state": ModalityConfig(delta_indices=[0], modality_keys=list(embodiment.groups)),
            "action": ModalityConfig(
                delta_indices=list(range(embodiment.horizon)),
                modality_keys=list(embodiment.groups),
                action_configs=[
                    ActionConfig(
                        rep=ActionRepresentation(group.representation),
                        type=ActionType.NON_EEF,
                        format=ActionFormat.DEFAULT,
                    )
                    for group in embodiment.groups.values()
                ],
            ),
            "language": ModalityConfig(delta_indices=[0], modality_keys=[f"annotation.{_LANGUAGE}"]),
        },
        embodiment_tag=EmbodimentTag.NEW_EMBODIMENT,
    )
