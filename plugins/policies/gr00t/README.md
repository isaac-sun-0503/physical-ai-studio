# Physical AI GR00T Policy Plugin

This plugin connects NVIDIA [Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T) N1.7 to the Physical AI engine and Runtime:

- **Train** with GR00T's own `launch_finetune.py` through `Engine.create("gr00t")` or `physicalai train gr00t`.
- **Infer** through Runtime's `InferenceModel` with a native PyTorch package.
- **Export** an OpenVINO package by applying the [Robotics AI Suite `gr00t-n1d7-ov`](https://github.com/open-edge-platform/robotics-ai-suite/tree/main/src/pipelines/gr00t-n1d7-ov) patch series to the same upstream commit.

## How it is built

The plugin follows the canonical rich plugin layout (`envs/`, `engine/`, `runtime/`, `worker/`). It declares each project source and `physicalai.isolate` sync profile in `envs/__init__.py`. Runtime can prepare these environments with only `physicalai` and the plugin installed; `envs/` and `runtime/` never import `physicalai.engine` or require `physicalai-train`. The optional `engine/` package wires the same declarations to `Gr00tEngine` and `Enablement` metadata for training and export:

| Environment                  | Source (`envs/__init__.py`)                                                            | Used for                                |
| ---------------------------- | -------------------------------------------------------------------------------------- | --------------------------------------- |
| `default`                    | `GitProject`: Isaac-GR00T at the pinned commit, its own `uv.lock`                      | Training and PyTorch inference (CUDA)   |
| `xpu-training`               | `BundledProject`: same Isaac-GR00T commit, separately locked XPU dependencies         | Opt-in single Intel GPU training (Linux x86-64) |
| `robotics-ai-suite-openvino` | Same commit plus the Suite's 8 OpenVINO patches, declared by the OpenVINO `Enablement` | OpenVINO export and inference (CPU/GPU) |

GR00T pins `transformers==4.57.3`, `numpy==1.26.4`, `torch==2.7.1`, and Python `<3.13`; Physical AI Runtime requires `transformers>=5.15`. GR00T is therefore never imported in the host: training and export run through Engine's `run_worker`, and Runtime inference runs in a worker of the package's environment.

To materialize the `robotics-ai-suite-openvino` environment, Runtime isolate fetches the pinned upstream commit and checks `HEAD`. It then reads each patch, verifies its SHA-256, applies the series with `git am`, checks the resulting Git tree, and runs `uv sync --frozen` on the checkout's lock.

Runtime isolate caches environments under `~/.cache/physicalai/isolate/<key>` (override with `PHYSICALAI_ISOLATE_CACHE`). The key hashes the source and sync profile, including the Python version; a changed commit, reviewed patched tree, or profile builds a new environment.

With `physicalai-train` installed, the CLI and the Runtime adapter prepare environments through the engine, as training and export do: every path uses the uv installed with Studio and records the labels that let `physicalai engine list` show the environment and `physicalai engine prune` remove it. A Runtime-only install prepares the same cached environment through isolate, with the uv the plugin depends on. The Runtime adapter starts its inference worker through isolate as well, in its own process group, which stops with the host.

## Where the patches live

The Robotics AI Suite team owns the OpenVINO patches today, so `envs/__init__.py` declares them as `PublishedPatches` pinned to the Suite revision. Runtime isolate downloads them and verifies the per-file digests.

If the patch maintainers contribute here instead, the patches live in the plugin, and only the declaration changes:

```python
OPENVINO_PATCHES = BundledPatches(_PACKAGE / "patches" / "openvino", tree="d657bcb...", license="Apache-2.0")
OPENVINO = Environment(..., source=GitProject(UPSTREAM.repository, UPSTREAM.revision, patches=OPENVINO_PATCHES))
```

Their workflow stays Git-native:

1. Develop on the pinned Isaac-GR00T commit, then run `git format-patch <commit>..HEAD -o src/physicalai_gr00t_policy_plugin/patches/openvino/`.
2. Run `physicalai engine prepare gr00t --enablement robotics-ai-suite-openvino`. With a stale tree pin, the error reports the new tree; pin it after review.
3. Run the validation checks below and open a pull request reviewed by the patch owners.

Bundled digests are computed from the files, so adding or editing a patch builds a new environment without editing any checksum; the tree pin is the reviewed result. Moving the Suite's eight patches unchanged into the plugin reproduces tree `d657bcb` and keeps the environment key, so existing environments and packages stay valid. Layers allow a gradual move:

```python
patches = (
    PublishedPatches(..., files=suite_files[:4], tree=intermediate_tree),
    BundledPatches(local, files=own_files, tree=final_tree),
)
```

## Workflow

```python
from physicalai.engine import Engine
from physicalai_gr00t_policy_plugin.engine import FinetuneConfig

engine = Engine.create("gr00t")
run = engine.train(
    FinetuneConfig(
        base_model_path="nvidia/GR00T-N1.7-3B",
        dataset_path="/data/libero_demo",  # LeRobot v2.1 or v3.0, with meta/modality.json
        embodiment_tag="LIBERO_PANDA",
        output_dir="runs/gr00t-libero",
        max_steps=2000,
        global_batch_size=32,
    ),
)

native = engine.export(run, "exports/gr00t-native")  # PyTorch package
openvino = engine.export(run, "exports/gr00t-openvino", backend="openvino")  # Suite patches

with Engine.load(openvino) as model:
    actions = model.predict_action_chunk(
        {
            "images": {"image": front_rgb, "wrist_image": wrist_rgb},  # HWC uint8
            "state": state_vector,  # flat, per meta/modality.json
            "task": "put the white mug on the plate",
        },
    )
```

The CLI consumes the device selector and Studio SO-101 confirmations, then passes native flags to `launch_finetune.py`:

```bash
physicalai train gr00t --base-model-path nvidia/GR00T-N1.7-3B \
  --dataset-path /data/libero_demo --embodiment-tag LIBERO_PANDA --output-dir runs/gr00t-libero
physicalai engine prepare gr00t                                          # optional pre-provisioning
physicalai engine prepare gr00t --enablement robotics-ai-suite-openvino
```

`FinetuneConfig` is NVIDIA's own `gr00t.configs.finetune_config.FinetuneConfig`, the dataclass upstream's launcher parses with `tyro`. It imports only `dataclasses`, so the plugin vendors it verbatim from the pinned Isaac-GR00T commit (`engine/finetune_config.py`, guarded by a revision and SHA-256 pin) instead of importing GR00T, whose Python/Torch/Transformers dependencies conflict with Runtime. `engine.train()` renders every field as the native flags the worker passes to `launch_finetune.py`, so the Python and CLI interfaces are the same. Studio's settings schema is `FinetuneConfig` without `dataset_path` and `output_dir`, which Studio owns, and with `base_model_path` defaulting to `nvidia/GR00T-N1.7-3B`.

Training runs on one GPU. `device="cuda:N"` picks it; otherwise the worker keeps the first GPU that `CUDA_VISIBLE_DEVICES` lists, because GR00T cannot run under the `DataParallel` wrapper that Transformers' `Trainer` uses when it sees several. Each checkpoint holds the fp32 weights (about 12.6 GB) and, by default, the optimizer state (about 9 GB more with the diffusion head tuned), and upstream keeps five. `save_only_model=True` (`--save-only-model`) drops the optimizer state, so that checkpoint cannot resume training; `save_total_limit` (`--save-total-limit`) caps how many are kept.

For a robot that GR00T has no embodiment for, train with `NEW_EMBODIMENT` and an upstream modality config, which names the state and action groups, the action horizon, and which actions are relative. Upstream's SO-100 config is `examples/SO100/so100_config.py` in the Isaac-GR00T checkout:

```bash
physicalai train gr00t --base-model-path nvidia/GR00T-N1.7-3B --dataset-path /data/so101 \
  --embodiment-tag NEW_EMBODIMENT --modality-config-path so100_config.py --output-dir runs/gr00t-so101
```

The checkpoint keeps that config, so export and inference need only the dataset's `meta/modality.json`.

### Studio SO-101 recording to Intel GPU

Select the finalized local Studio v3 dataset directory (the one containing `meta/info.json`).
Use `NEW_EMBODIMENT` without `--modality-config-path`. Confirm `--so101-actions absolute`
**only** for recorded absolute joint and gripper targets, not deltas. The bundled NVIDIA
config learns 16 steps of arm targets relative to current state and absolute gripper targets.
Both vectors must be shoulder pan, shoulder lift, elbow flex, wrist flex, wrist roll, gripper,
in that order. The plugin never guesses from vector size. It detects front and wrist cameras
by name; for ambiguous names choose `--so101-front table --so101-wrist hand` using the
listed camera names. `Gr00tEngine.run` accepts the same confirmations in Studio settings
(`so101_actions`, `so101_front`, `so101_wrist`); Studio supplies `dataset` and `output_dir`.

On Ubuntu with the prerequisites below, run from `plugins/policies/gr00t`:

```bash
uv sync --extra train
export DATASET=/data/so101
uv run --extra train physicalai train gr00t --device xpu \
  --dataset-path "$DATASET" --embodiment-tag NEW_EMBODIMENT --so101-actions absolute \
  --base-model-path nvidia/GR00T-N1.7-3B --output-dir "$PWD/runs/so101-xpu" \
  --num-gpus 1 --global-batch-size 1 --dataloader-num-workers 0 \
  --no-tune-diffusion-model --warmup-ratio 0 --weight-decay 0 \
  --shard-size 1024 --num-shards-per-epoch 4 \
  --max-steps 1 --save-steps 1 --save-total-limit 1 --save-only-model
```

For CUDA, omit `--device xpu` and use a separate `runs/so101-cuda` output. This is a
one-update smoke test, not a deployable policy. Before launching SFT the worker decodes
both streams with CPU TorchCodec and checks timestamps, episode boundaries, vectors and
task labels. It creates a private `so101-*` dataset view in the output directory with
generated or validated existing `meta/modality.json`, independent statistics and symlinks
to the original data. Keep the recording and view in place through export. A conflicting
mapping stops preparation; an explicit custom config without preset flags uses the native path.

Check `checkpoint-1` and the final model in the run root. Export **that saved final model**
with its recorded dataset view and run one offline prediction on Intel GPU, without a robot:

```bash
uv run --extra train python - <<'PY'
import json
from pathlib import Path
import av
import pandas as pd
from physicalai.engine import Engine
from physicalai_gr00t_policy_plugin.engine import Gr00tEngine

run = Path("runs/so101-xpu")
record = json.loads((run / "physicalai_run.json").read_text())
assert record["global_step"] >= 1 and (run / "checkpoint-1/config.json").is_file()
root = Path(record["dataset_path"])
package = Gr00tEngine.export(run, "exports/so101", backend="openvino")
mapping = json.loads((root / "meta/modality.json").read_text())
images = {}
for role, entry in mapping["video"].items():
    key = entry.get("original_key", "observation.images." + role)
    first = sorted((root / "videos" / key).glob("chunk-*/*.mp4"))[0]
    with av.open(str(first)) as video:
        images[key.removeprefix("observation.images.")] = next(video.decode(video=0)).to_ndarray(format="rgb24")
row = pd.read_parquet(root / "data", filters=[("index", "==", 0)]).iloc[0]
tasks = pd.read_parquet(root / "meta/tasks.parquet")
task = tasks.index[tasks.task_index == row.task_index][0]
with Engine.load(package, device="GPU") as model:
    actions = model.predict_action_chunk({"images": images, "state": row["observation.state"], "task": task})
    print(actions)
PY
```

### Intel GPU fine-tuning (experimental)

Select XPU explicitly with `Engine.create("gr00t", device="xpu")` or place `--device xpu` immediately after `physicalai train gr00t`. Omitting the selector keeps CUDA training. The isolated XPU worker uses Python 3.10, PyTorch 2.7.1+XPU and CPU TorchCodec 0.4.0 with FFmpeg 6; the native Isaac-GR00T launcher and checkpoint format are unchanged. The worker requires one visible BF16-capable Intel GPU and refuses CPU or CUDA fallback. On a multi-GPU host, select the intended card with `ZE_AFFINITY_MASK` before starting Studio; the selected card is then `xpu:0` in the worker.

On Ubuntu 24.04 x86-64, install the Intel GPU compute runtime and FFmpeg 6 system libraries. Authenticate to Hugging Face with access to the GR00T checkpoint and its gated `nvidia/Cosmos-Reason2-2B` backbone. In a separate Isaac-GR00T checkout at `3df8b3825d67f755e69141446f4315f281b9b7e6`, fetch the SO-101 example with `git lfs pull --include="demo_data/cube_to_bowl_5/**"`. From that checkout:

```bash
physicalai engine prepare gr00t --enablement xpu-training --accelerator xpu  # optional
physicalai train gr00t --device xpu \
  --base-model-path nvidia/GR00T-N1.7-3B \
  --dataset-path "$PWD/demo_data/cube_to_bowl_5" \
  --modality-config-path "$PWD/examples/SO100/so100_config.py" \
  --embodiment-tag NEW_EMBODIMENT --output-dir "$PWD/runs/gr00t-xpu" \
  --num-gpus 1 --global-batch-size 1 --dataloader-num-workers 0 \
  --no-tune-diffusion-model --warmup-ratio 0 --weight-decay 0 \
  --shard-size 1024 --num-shards-per-epoch 4 \
  --max-steps 10 --save-steps 10 --save-total-limit 1 --save-only-model
```

Look for `checkpoint-10` under the output directory. The native launcher also saves the final model at the output root; budget disk for both copies. Model-only checkpoints can be loaded as weights for a new run but do not resume optimizer state. The earlier native B70 trial verified 10 optimizer updates and a fresh model-only reload on Ubuntu 26.04.1 with isolated FFmpeg 6 libraries. The integrated Studio command on Ubuntu 24.04 still needs an end-to-end hardware run. Inference and export keep their existing environment selection.

Upstream-released checkpoints package the same way; pass the dataset that defines the I/O mapping and the embodiment:

```python
Gr00tEngine.export_openvino(
    "GR00T-N1.7-LIBERO/libero_10", "exports/libero", dataset_path="/data/libero_demo", embodiment_tag="LIBERO_PANDA"
)
```

Two export options decide what Runtime sends the robot; every export method takes them:

- `n_action_steps` runs only the first _n_ actions of each predicted chunk before predicting again (Runtime's `action_chunk_trimmer`). By default Runtime runs the whole chunk.
- `gripper` sends a binary command in place of the gripper prediction, for a model that learned another gripper convention than the robot or simulator takes.

NVIDIA's own LIBERO evaluation runs the released checkpoints with 8 actions per chunk and converts their gripper (learned in [0, 1] with 1 = open) to LIBERO's -1 = open, +1 = close. `LIBERO_GRIPPER` does the same:

```python
from physicalai_gr00t_policy_plugin.runtime.descriptor import LIBERO_GRIPPER

Gr00tEngine.export_native(
    "GR00T-N1.7-LIBERO/libero_spatial",
    "exports/libero_spatial",
    dataset_path="/data/libero_demo",
    embodiment_tag="LIBERO_PANDA",
    n_action_steps=8,
    gripper=LIBERO_GRIPPER,
)
```

To drive a robot or a simulator, give the package to Runtime's control loop. `PolicySource` names each camera's image after its key in `cameras`, so the keys must be the dataset's camera names:

```python
from physicalai.inference import InferenceModel
from physicalai.runtime import AsyncExecution, PolicySource, RobotRuntime

runtime = RobotRuntime(
    robot=robot,
    cameras={"front": front_camera, "wrist": wrist_camera},  # the dataset's camera names
    fps=30.0,
    action_source=PolicySource(
        InferenceModel("exports/gr00t-native"),
        execution=AsyncExecution(),  # predicts the next chunk while the current one plays
        task="sort the blocks",
    ),
)
with runtime:
    runtime.run(duration_s=60)
```

## Datasets

GR00T trains on LeRobot datasets that carry GR00T's `meta/modality.json`, which names the state and action slices, the cameras, and the task annotation (see upstream's [data preparation guide](https://github.com/NVIDIA/Isaac-GR00T/blob/main/getting_started/data_preparation.md)). Upstream reads only LeRobot v2.1. The training and export workers also read LeRobot v3.0, the format Studio records, in place:

- The episode and task tables come from `meta/episodes/` and `meta/tasks.parquet`.
- Each episode's rows come from the parquet file it shares with other episodes.
- Each frame is decoded from the shared video file by position, as upstream decodes v2.1: the episode's start time times the frame rate counts the frames before it. Training stops if an episode starts between two frames.

GR00T normalizes with each feature's mean, std, min, max, q01, and q99. Current LeRobot records all of them, so GR00T leaves `meta/stats.json` as it is and only adds `meta/relative_stats.json` for actions that the modality config makes relative. A v3.0 dataset recorded before LeRobot added quantiles lacks q01 and q99. Upstream would then replace the whole file with its own statistics, dropping LeRobot's image statistics and counts; the worker instead adds only the missing statistics, computed by upstream, and keeps every existing entry.

## Runtime packages

```text
<package>/
├── manifest.json            backend "gr00t", postprocessors from the export options
└── gr00t_n1d7.gr00t/
    ├── package.json         format, embodiment, I/O mapping, pins, export verification
    ├── model/               native checkpoint (safetensors and JSON only)
    └── openvino/            Suite single IR plus config/
```

`package.json` records the environment name, its stable package identity key, and its pins (upstream commit, patch digests, patched tree). Runtime refuses a package whose environment key differs from the installed plugin's. The I/O mapping comes from the dataset's `meta/modality.json`: camera names, state slices, and action slices.

`Engine.load(package, seed=0)` draws GR00T's flow-matching noise from a seeded CPU generator, so native and OpenVINO packages receive identical noise and their actions can be compared directly.

## Model access

`nvidia/GR00T-N1.7-3B` and `nvidia/GR00T-N1.7-LIBERO` are public. Their backbone repository, `nvidia/Cosmos-Reason2-2B`, is gated: accept its license on Hugging Face before training or inference. GR00T builds the backbone from that repository's configuration and processor files, then overwrites every backbone weight with the checkpoint's.

For development without that access, `Gr00tEngine(backbone_source="Qwen/Qwen3-VL-2B-Instruct")` (or `PHYSICALAI_GR00T_BACKBONE_SOURCE=Qwen/Qwen3-VL-2B-Instruct`) builds the identically shaped public Qwen3-VL-2B architecture instead. Tokenization and image preprocessing then differ from NVIDIA's model, so packages record the substitution and Runtime warns when loading them. Do not deploy such packages.

## Security

- No pickle crosses the process boundary: frames carry JSON plus raw buffers of numeric dtypes.
- Workers refuse to execute code from model repositories, even though upstream requests `trust_remote_code=True`.
- Packages copy only safetensors, JSON, and YAML; checkpoint pickles such as `training_args.bin` are excluded.
- GR00T's ZMQ `PolicyServer` is not used: it binds `0.0.0.0` and decodes msgpack-numpy (which unpickles object arrays) before checking its token.

## Validation

Unit tests run without network, GPU, or model weights:

```bash
cd plugins/policies/gr00t && uv run --extra train --extra tests pytest tests
```

With `PHYSICALAI_RUN_GR00T_ENV_TESTS=1`, `tests/test_lerobot_v3.py` also reads LeRobot v3.0 datasets through upstream's own loader in the prepared `robotics-ai-suite-openvino` environment (CPU, about 2 GB, needs the `ffmpeg` command).

For live GPU end-to-end validation (requires a CUDA GPU and about 20 GB of environment and weight downloads), run native fine-tuning via the CLI, then export and load native and OpenVINO packages with `Gr00tEngine.export(...)` and `Engine.load(...)`:

```bash
physicalai train gr00t --base-model-path nvidia/GR00T-N1.7-3B \
  --dataset-path /data/libero_demo --embodiment-tag LIBERO_PANDA \
  --output-dir /tmp/gr00t-run --max-steps 20 --global-batch-size 8
```

Reference end-to-end measurements across both environments with `nvidia/Cosmos-Reason2-2B` on an RTX A6000 host with 16 CPU cores:

| Check                                      | Fine-tuned (20 steps, batch 8)                   | Released `GR00T-N1.7-LIBERO`                       |
| ------------------------------------------ | ------------------------------------------------ | -------------------------------------------------- |
| Native package and Runtime (CUDA)          | 12.6 GB; loads in 11 s; 0.13 s per 16-step chunk | 6.9 GB; loads in 12 s; 0.15 s per chunk            |
| OpenVINO export (Suite patches)            | 105 s; 6.3 GB fp16 IR; cosine 1.0, MAE 2.0e-5    | 98 s; 6.3 GB fp16 IR; cosine 0.9999994, MAE 8.2e-5 |
| OpenVINO Runtime (CPU)                     | loads in 25 s; 1.2 s per chunk                   | loads in 25 s; 1.4 s per chunk                     |
| Native vs OpenVINO, same seeded noise      | mean 5.1e-4, max 4.2e-3                          | mean 9.8e-4, max 6.3e-3                            |
| Chunk MAE vs dataset actions (zero: 0.216) | 0.36 (20 steps is not a trained policy)          | 0.0133 native, 0.0134 OpenVINO                     |
| Reset and replay; package after inference  | identical; unchanged                             | identical; unchanged                               |

The released checkpoint's agreement with recorded actions checks the Runtime I/O mapping end to end: a swapped camera or a misaligned state or action slice would not reach 0.013.

Provisioning from an empty uv cache takes about 4 minutes for `native` (15 GB, including TensorRT and flash-attn) and under a minute for `openvino` (2 GB).

## Limitations

- Training defaults to CUDA. The separate XPU profile is experimental and requires Linux x86-64.
- Training runs on one GPU. Upstream's multi-GPU recipe (`torchrun` with `num_gpus` above 1) is not supported yet.
- Studio's application does not train GR00T or run GR00T packages yet: it imports only its own policies and loads only `openvino` and `torch` exports. Use the engine API, the CLI, and Runtime directly.
- Outside the Studio SO-101 preset, datasets need GR00T's `meta/modality.json`.
- Observations must have a single frame per modality (`delta_indices == [0]`).
- Deployment needs the backbone repository in the Hugging Face cache: GR00T constructs the backbone before loading checkpoint weights.
