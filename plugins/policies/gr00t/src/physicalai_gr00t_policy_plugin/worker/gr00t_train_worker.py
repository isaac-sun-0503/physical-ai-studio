# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Run upstream GR00T fine-tuning inside the pinned native environment.

Runs Isaac-GR00T's own ``launch_finetune.py`` with its native flags, in both
hosted mode (progress and cancellation through ``ctx``) and direct CLI mode
(inherited streams; ``--help`` exits). ``gr00t_patches.finetune`` lists what
Physical AI adapts around the run, and records ``physicalai_run.json`` beside
the checkpoint so a later export knows the dataset and embodiment.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

import gr00t_patches as patches

if TYPE_CHECKING:
    from collections.abc import Sequence

BACKBONE_ENV = "PHYSICALAI_GR00T_BACKBONE_SOURCE"


def train(ctx: Any, argv: Sequence[str], *, accelerator: str = "cuda") -> dict[str, str]:
    """Fine-tune with native GR00T arguments.

    Returns:
        The output directory, which is also the final checkpoint.

    Raises:
        RuntimeError: If the installed GR00T package does not provide the native launcher.
        ValueError: If the training accelerator is unsupported.
    """
    ctx.raise_if_cancelled()
    if accelerator == "xpu":
        from gr00t import __file__ as gr00t_file

        if gr00t_file is None:
            msg = "The XPU worker could not locate the installed Isaac-GR00T package."
            raise RuntimeError(msg)
        script = Path(gr00t_file).parent / "experiment" / "launch_finetune.py"
        if not script.is_file():
            msg = f"The XPU worker could not find the native Isaac-GR00T launcher: {script}"
            raise RuntimeError(msg)
    elif accelerator == "cuda":
        patches.use_one_gpu()
        script = patches.project_dir(ctx) / "gr00t" / "experiment" / "launch_finetune.py"
    else:
        msg = f"Unsupported GR00T training accelerator: {accelerator!r}."
        raise ValueError(msg)
    if any(arg.startswith("--so101-") for arg in argv) or (
        any(arg.upper().split("=")[-1] == "NEW_EMBODIMENT" for arg in argv)
        and not any(arg.startswith(("--modality-config-path", "--modality_config_path")) for arg in argv)
    ):
        from gr00t_so101 import prepare_training

        argv = prepare_training(argv, ctx.raise_if_cancelled)
    with patches.finetune(ctx, backbone=os.environ.get(BACKBONE_ENV) or None, accelerator=accelerator) as run:
        patches.run_script(script, argv)
    run.raise_if_cancelled(ctx)
    return {"output_dir": str(run.output_dir), "checkpoint": str(run.output_dir)}
