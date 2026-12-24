# Video to Data (V2D)

An end-to-end pipeline that turns human demonstration videos into 3D scene assets and robot training data.

**[Documentation](https://nvidia-isaac.github.io/video_to_data/)** · **[Robotic Grounding project page](https://nvidia-isaac.github.io/video_to_data/chord/)** · **[Tech report](https://nvidia-isaac.github.io/video_to_data/chord/chord.pdf)** · **[Dataset](https://huggingface.co/collections/nvidia/video-to-data)**

---

## Contents

- [Overview](#overview)
- [Inputs](#inputs)
- [Packages](#packages)
- [Prerequisites](#prerequisites)
- [Quickstart](#quickstart)
  - [Path A: ingest a video](#path-a-ingest-a-video)
  - [Path B: reconstruct](#path-b-reconstruct)
  - [Path C: train a policy](#path-c-train-a-policy)
- [Design notes](#design-notes)
- [Contributing](#contributing)

---

## Overview

Video to Data (V2D) turns raw human demonstrations into robot training data in three stages. Each stage runs on its own and writes its artifacts to disk, so you can stop, inspect, cache, and recompose the pipeline at any boundary.

1. **Video Ingestion Agent** - a LangGraph-based agentic workflow that splits a demonstration video into time-bounded action clips, extracts an entity-relation scene graph, and stores per-frame SigLIP-2 image embeddings. The output is a queryable action database (`graph.db` plus `vector.db`) that lets later stages pick clips with natural-language retrieval instead of processing every clip in the video.
2. **Reconstruction** - containerized vision modules turn the selected RGB (color) or stereo clips into per-frame depth, object masks, textured meshes, object poses in six degrees of freedom (6-DoF), and SMPL human body parameters (a parametric model of the human body shape and pose). The multi-view pipelines (`run_mv_hoi_reconstruction`, `run_mv_calibration`) run the full human-object interaction (HOI) reconstruction from a rosbag (a recorded bundle of synchronized sensor topics).
3. **Robotic Grounding** - human motion is retargeted onto a target robot embodiment, then the reconstructed scene and retargeted motion drive NVIDIA Isaac Lab environments trained with RSL-RL (a reinforcement learning library using proximal policy optimization, PPO) to produce policies for the robot.

## Inputs

Each stage consumes what the previous one produced:

- **Ingestion** needs a demonstration video. The reconstruction package ships a small test video (`reconstruction/modules/v2d_moge/assets/test_video.mp4`) if you want something to run against.
- **Reconstruction** needs clips plus, for the multi-view pipelines, a rosbag, camera extrinsics, and an object mesh.
- **Robotic Grounding** needs human motion data. The datasets used in the examples (taco, hot3d, arctic) are downloaded from their original public sources; see [robotic_grounding/docs/SETUP.md](robotic_grounding/docs/SETUP.md).

Stages are independent: you can run only the ones you need.

## Packages

| Package | Role | Runtime |
|---|---|---|
| [`video_ingestion_agent/`](video_ingestion_agent/) | Video to action segments, entity scene graph, and frame embeddings. LangGraph pipeline (segment, verify/refine, entity graph, embeddings), a natural-language retrieval agent, and an optional Gradio web UI. | Python virtual environment plus a vLLM model server |
| [`reconstruction/`](reconstruction/) | Video to depth, masks, meshes, 6-DoF object poses, and human body parameters. A set of containerized modules plus multi-view pipelines; see [reconstruction/README.md](reconstruction/README.md) for the module list. | Docker, one image per module |
| [`robotic_grounding/`](robotic_grounding/) | Reinforcement learning training on NVIDIA Isaac Lab with RSL-RL, plus motion retargeting utilities. | Docker |

## Prerequisites

- Docker with GPU support ([install guide](https://docs.docker.com/engine/install/ubuntu/))
- [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html)
- Python 3.10 or newer
- [`uv`](https://docs.astral.sh/uv/) for the Python environment in `video_ingestion_agent`
- [git-lfs](https://git-lfs.com/) (Git Large File Storage), used to fetch robot assets and datasets
- A GPU with enough memory to load the vision-language model (VLM) served by vLLM. Check the hardware requirements in [video_ingestion_agent/README.md](video_ingestion_agent/README.md).

The HOI object-reconstruction pipeline is validated on RTX A6000 (compute capability SM 86) and L40S (SM 89). Blackwell GPUs with compute capability 12.0 (`sm_120`), including RTX PRO 6000 Blackwell, are not supported by the TensorRT and cuVSLAM (NVIDIA visual SLAM library) versions used by `v2d_cusfm`. The container build and pipeline launcher check this before starting; see the GPU compatibility section of [reconstruction/modules/v2d_hoi_object_reconstruction/README.md](reconstruction/modules/v2d_hoi_object_reconstruction/README.md).

## Quickstart

### Path A: ingest a video

Produces the queryable action database.

```bash
cd video_ingestion_agent

uv venv .venv && source .venv/bin/activate
uv pip install -e ".[all]"     # vLLM, webapp, benchmark, dev tools

# 1. Start the vLLM server (loads the VLM, about a minute)
python scripts/serve.py -c configs/ingestion.yaml

# 2. Ingest a video: segmentation, entity graph, report
python scripts/run_ingestion.py path/to/video.mp4 \
  -c configs/ingestion.yaml --no-verify -o runs/my_run

# 3. Retrieve clips with natural language
python scripts/run_retrieval.py "Find clips where someone picks up a mug" \
  -d outputs/ -c configs/retrieval.yaml

# 4. Or browse interactively in the web UI
python scripts/run_webapp.py
```

See [video_ingestion_agent/README.md](video_ingestion_agent/README.md) for hardware requirements, the full extras list, the verify/refine loop, and batch ingestion across multiple GPUs.

### Path B: reconstruct

Produces depth, masks, meshes, poses, and body parameters.

```bash
cd reconstruction

# Install host-side orchestration wrappers (lightweight, no ML dependencies)
./scripts/install_pacakages.sh    # the filename is spelled this way in the repo

# Build per-module Docker images
./scripts/build_containers.sh

# Minimal video-to-depth example (MoGe, a monocular depth estimation model)
python -m v2d.moge.docker.run_download_weights --output_dir data/weights/moge
python -m v2d.moge.docker.run_video_to_depth \
  --video_path modules/v2d_moge/assets/test_video.mp4 \
  --depth_folder data/outputs/moge/depth \
  --intrinsics_folder data/outputs/moge/intrinsics \
  --weights_path data/weights/moge
```

Full multi-view HOI pipeline (rosbag to textured object mesh plus SMPL body):

```bash
python -m v2d.pipelines.run_mv_hoi_reconstruction \
  --rosbag_path /data/rosbags/session1 \
  --output_dir  /data/datasets/session1 \
  --extrinsics_camera_params_path /data/datasets/calibration/extrinsics/edex \
  --obj_mesh_path /data/meshes/object.glb
```

See [reconstruction/README.md](reconstruction/README.md) for the module reference, including the Grounding DINO (open-vocabulary detection), SAM2 (segmentation), FoundationPose (6-DoF pose tracking), and SAM3D-Body modules.

### Path C: train a policy

Start with [robotic_grounding/docs/SETUP.md](robotic_grounding/docs/SETUP.md), which covers the two Docker images, downloading each dataset from its original public source, the directory layout, and the full hand-to-robot retargeting pipeline.

Throughout, `<HMD>` is a directory you choose, for example `~/datasets/human_motion_data`, that holds `mano/` (the MANO hand model assets) and one subdirectory per dataset (`taco/`, `hot3d/`, and so on).

```bash
cd robotic_grounding

# One-time host setup (git-lfs, pre-commit) plus robot assets from Git LFS
bash workflow/setup_deps.sh
git lfs pull

# Build both pipeline images (loader and robotic-grounding) in one shot
python scripts/run_pipeline_docker.py --build-only

# Run the pipeline on a dataset (download it first, per docs/SETUP.md)
python scripts/run_pipeline_docker.py taco \
    --hmd "$HMD" --mano-dir "$HMD/mano" --max-sequences 2     # small smoke test
```

Reproduce the example sequences (arctic, hot3d, taco) in a self-contained workspace. See [robotic_grounding/docs/EXAMPLE_SEQUENCES.md](robotic_grounding/docs/EXAMPLE_SEQUENCES.md) for the sequence list and prerequisites:

```bash
HMD="$HMD" ./run_example_sequences.sh
# writes RL-ready parquet files under <HMD>/example_sequences/<dataset>/<dataset>_processed/
```

Then enter the Isaac Lab container and train a policy on the retargeted motion:

```bash
./workflow/run.sh build
./workflow/run.sh start          # optional arguments: version, gpu id
python scripts/rsl_rl/train.py --task Sharpa-V2D-v0    # inside the container
```

See [robotic_grounding/README.md](robotic_grounding/README.md) for retargeting, the visualizer that plays retargeted sequences as interactive 3D animations in a browser, debug environments, and task definitions.

## Design notes

- **Host orchestration, containerized inference.** The host runs thin Python wrappers that `docker run` each module, and the ML dependencies live inside the module images. The host is meant to stay free of CUDA and PyTorch.
- **Typed contracts between packages.** Modules are intended to exchange typed dataclasses from [`v2d_common`](reconstruction/modules/v2d_common/) (`DepthImage`, `CameraIntrinsics`, `Transform3d`, `BoundingBox`, `Mask`) rather than raw arrays across package boundaries.
- **File-based dataflow.** Modules write intermediate artifacts to disk (depth PNGs, pose JSONs, mask PNGs, and so on), which allows independent execution, caching, and pipeline composition through [`v2d_pipelines`](reconstruction/modules/v2d_pipelines/).

## Contributing

See the contributing section of [reconstruction/README.md](reconstruction/README.md) for adding new reconstruction modules. Each new module must expose a Docker image, a `run_download_weights` entry point if it needs weights, a `run_shell` entry point, and a typed API surface consistent with `v2d_common`.
