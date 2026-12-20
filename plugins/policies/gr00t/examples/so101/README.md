# Configure a Studio recording for GR00T

Run from `plugins/policies/gr00t` in a source checkout. These example files are
not installed in the worker. For an SO-101 follower with the exact layout below,
use the [one-update command and offline OpenVINO check](../../README.md#studio-v3-recording-to-intel-gpu)
directly. Confirm the recorder writes **absolute joint and gripper position targets**.
The `.pos` suffix alone does not establish this.

## Set up a different robot

First check that the checkpoint supports your dimensions, camera count, action horizon
and joint-space control. This interface does not select a compatible model for you.
It supports named floating-point state and action vectors covering the same joints,
RGB video, and an integer task ID. It does not convert units, velocities, recorded
deltas, or end-effector poses. For other conventions use NVIDIA's custom config path.

```bash
export DATASET=/data/my-recording
export MAPPING="$PWD/my-robot"
mkdir "$MAPPING"
cp examples/so101/{embodiment,modality}.json "$MAPPING/"
python3 -m json.tool "$DATASET/meta/info.json"
```

1. Edit [embodiment.json](embodiment.json) from your robot's control definition.
   Match `robot_type` exactly to the recording after checking the actual hardware.
   Give each control group a unique name and list `joints` in policy order. Check
   the controller's state and command names, units, signs and gripper convention.
   `representation` describes what NVIDIA learns: `relative` subtracts the current
   state from absolute targets, `absolute` keeps targets unchanged. The example uses
   a relative five-joint arm and an absolute gripper. Set `horizon` to a positive
   number of action frames supported by your checkpoint (16 in this example).
2. Edit [modality.json](modality.json) from `info.json` → `features`. Use the exact
   state and action `column` keys. For each vector separately, find each group's
   zero-based first index in `names` and put it in `starts`. Width comes from the
   group's joint count. For example, if gripper comes first, use
   `{"gripper": 0, "single_arm": 1}`. Groups must be contiguous internally,
   non-overlapping, and cover the vector. Within each group the recorded order must
   match the embodiment. A trailing `.pos` is optional. If the recording calls
   `shoulder_pan` `base_motor.pos`, add `"aliases": {"shoulder_pan": "base_motor.pos"}`
   inside the relevant vector binding. Never rename a different joint to force a match.
3. Bind each `video` role to a distinct full `observation.images.*` video key.
   Inspect a frame to confirm placement, not just the name. Bind `language` to the
   per-frame integer feature referencing `task_index` in `meta/tasks.parquet`.
   Check `meta/episodes/` instructions against the task texts. Keep
   `"recorded_actions": "absolute"` only after confirming the recorder's semantics.
4. For another capture with different cameras, columns or group offsets, reuse
   the embodiment and change only the modality file. For new hardware or a change
   to the control contract, review the embodiment first and recheck all bindings.
   This input `modality.json` is **not** NVIDIA's generated `meta/modality.json`;
   do not copy it into the recording.

## Validate and run one update

Follow the [Ubuntu prerequisites](../../README.md#intel-gpu-fine-tuning-experimental).
Use a new output directory outside the recording. For CUDA omit `--device xpu`.

```bash
uv run --extra train physicalai train gr00t --device xpu \
  --base-model-path nvidia/GR00T-N1.7-3B --dataset-path "$DATASET" \
  --embodiment-tag NEW_EMBODIMENT --embodiment-mapping "$MAPPING/embodiment.json" \
  --modality-mapping "$MAPPING/modality.json" --output-dir "$PWD/runs/my-robot" \
  --num-gpus 1 --global-batch-size 1 --dataloader-num-workers 0 \
  --no-tune-diffusion-model --warmup-ratio 0 --weight-decay 0 \
  --shard-size 1024 --num-shards-per-epoch 4 \
  --max-steps 1 --save-steps 1 --save-total-limit 1 --save-only-model
```

Alternatively, the engine settings accept the two paths, not executable code:

```python
import os
from pathlib import Path
from physicalai_gr00t_policy_plugin.engine import Gr00tEngine

folder = Path(os.environ["MAPPING"])
run = Gr00tEngine.run(
    settings={
        "embodiment_tag": "NEW_EMBODIMENT",
        "embodiment_mapping": str(folder / "embodiment.json"),
        "modality_mapping": str(folder / "modality.json"),
        "max_steps": 1, "save_steps": 1, "save_only_model": True,
        "global_batch_size": 1, "num_gpus": 1, "dataloader_num_workers": 0,
        "tune_diffusion_model": False, "warmup_ratio": 0.0, "weight_decay": 0.0,
        "shard_size": 1024, "num_shards_per_epoch": 4,
    },
    dataset=Path(os.environ["DATASET"]), output_dir=Path("runs/my-robot-api"), device="xpu",
)
```

Validation runs before training. Resolve mismatched names, indices, task IDs or
video timestamps at the source; do not bypass the checks. Verify `global_step`
in `physicalai_run.json`, `checkpoint-1/config.json` and the generated dataset view
at the recorded `dataset_path`. Keep the view and recording for export. A successful
update demonstrates execution, not safe robot behavior.
