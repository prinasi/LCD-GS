# HDR-3DGS

A research codebase for high dynamic range (HDR) novel view synthesis based on 3D Gaussian Splatting (3DGS), extended from [HDR-GS](https://arxiv.org/abs/2405.15125). It supports multiple Gaussian color representations (MLP color and LCD-GS luminance/chrominance decomposition), configurable luminance activation functions, and a unified training/evaluation pipeline that reports tonemapped PSNR/SSIM/LPIPS, rendering FPS, peak GPU memory, and training time.

## Features

- **HDR supervision**: scenes are trained against linear HDR (`.exr`) images; the loss is computed in mu-law tonemapped space (configurable via `use_tonemap_loss`).
- **Two representations** (`--representation`):
  - `3dgs` — MLP-based color field as in HDR-GS.
  - `lcdgs` — LCD-GS style decomposition into a luminance part plus color, which the activation is applied to.
- **Luminance activations** (`--activation`): `exp` (default), `softplus`, `relu`.
- **Config-driven**: every scene is fully described by a YAML file under `config/`; command-line flags override config values.
- **One-command pipeline**: `single_train.sh` trains, evaluates, benchmarks FPS, and prints a comparable per-scene metric table (including a mean row).
- **Full metrics**: tonemapped PSNR/SSIM/LPIPS on the test split, FPS benchmark (warmup + repeated timing), peak training memory, training time, and primitive count, saved to `metrics_summary.json`.
- **TensorBoard** logging of loss, number of gaussians, per-iteration time, learning rate, and evaluation metrics.

## Installation

Requires an NVIDIA GPU with CUDA. We recommend [Conda](https://docs.conda.io/en/latest/miniconda.html):

```sh
# clone with submodules (diff-gaussian-rasterization, simple-knn)
git clone https://github.com/prinasi/LCD-GS.git --recursive
cd HDR-3DGS

# if submodules were not fetched at clone time
git submodule update --init --recursive

# create the environment (pytorch 1.12.1 / python 3.7 / CUDA 11.6)
conda env create --file environment.yml
conda activate hdr_gs
```

`SIBR_viewers` is only needed for the interactive SIBR viewer; it is not required for training or evaluation.

`SIBR_viewers` is vendored into this repository (not a submodule) from
[`https://gitlab.inria.fr/sibr/sibr_core.git`](https://gitlab.inria.fr/sibr/sibr_core)
at commit `0103f7fd75deb0f392c339c74a4ec1cf728e31d1`, and carries local
modifications for Linux builds and this project's HDR features (SH3 default,
`3dgs`/`lcdgs` representations with `exp`/`softplus`/`relu` activations,
mu-law tonemapping, attribute-based PLY loading with luminance).

#### Building the viewer on Linux

Verified with GCC 9, Ninja, and FFmpeg 7 / OpenCV 4 / Assimp provided by the
conda environment. All build products land in `SIBR_viewers/build/` and
`SIBR_viewers/install/` — both are git-ignored, so building never bloats the
repository.

```sh
# rasterizer source needed by the SIBR HDR renderer (not vendored, taken from
# the official 3DGS repo)
git clone --depth 1 https://github.com/graphdeco-inria/gaussian-splatting /tmp/gaussian-splatting

# (optional) install the native deps into the conda env
conda install -c conda-forge opencv ffmpeg assimp ninja pkg-config

PKG_CONFIG_PATH=$CONDA_PREFIX/lib/pkgconfig cmake -S SIBR_viewers -B SIBR_viewers/build \
    -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_DOCUMENTATION=OFF \
    -DCMAKE_PREFIX_PATH=$CONDA_PREFIX \
    -DASSIMP_DIR=$CONDA_PREFIX \
    -DFFMPEG_DIR=$CONDA_PREFIX \
    -DOpenCV_DIR=$CONDA_PREFIX/lib/cmake/opencv4 \
    -DSIBR_CUDA_RASTERIZER_SOURCE_DIR=/tmp/gaussian-splatting/CudaRasterizer \
    -DBUILD_IBR_DATASET_TOOLS=OFF -DBUILD_IBR_ULR=OFF -DBUILD_IBR_REMOTE=OFF \
    -DBUILD_IBR_GAUSSIANVIEWER=ON

ninja -C SIBR_viewers/build -j "$(nproc)"
cmake --install SIBR_viewers/build
```

System packages work too (`apt install libassimp-dev libavcodec-dev
libavformat-dev libavutil-dev libswscale-dev libopencv-dev`); in that case drop
the `-D*_DIR` / `PKG_CONFIG_PATH` overrides or point them at `/usr`. If the
compiler complains about missing `-fpermissive` / C++17 flags in a reconfigured
tree, wipe the cache first: `rm -rf SIBR_viewers/build`.

Launch a newly trained model with:

```sh
SIBR_viewers/install/bin/SIBR_gaussianViewer_app --model-path output/bathroom
```

Legacy outputs whose `cfg_args` does not contain canonical representation and
activation fields can override them explicitly with
`--representation lcdgs --activation exp`.

## Dataset

Data lives under `data_hdr/` in two categories:

| Category | Config location | Scenes |
| --- | --- | --- |
| Synthetic | `config/<scene>.yaml` | `bathroom`, `bear`, `chair`, `desk`, `diningroom`, `dog`, `sofa`, `sponza` |
| Real | `config/real/<scene>.yaml` | `box`, `computer`, `desk`, `plushtoy` |

Each scene directory follows the COLMAP-based 3DGS layout:

```sh
data_hdr/
  |--synthetic
  |   |--bathroom
  |   |   |--exr/          # HDR ground truth, one .exr per view (e.g. 0.exr)
  |   |   |--images/       # LDR previews (e.g. 0_0.png) — for visualization
  |   |   `--sparse/0/     # COLMAP: cameras.bin, images.bin, points3D.bin/.ply
  |   ...
  `--real
      |--desk
      |   |--exr/          # HDR ground truth
      |   |--images/       # LDR previews
      |   `--sparse/0/     # COLMAP reconstruction
      ...
```

The scene loader reads camera poses and the initial point cloud from `sparse/0/` and loads the HDR images from `exr/` (the `images/` folder is not used for supervision). If `points3D.ply` is missing it is generated automatically from `points3D.bin`. With `--eval`, the views are split into train/test by taking every `llffhold`-th view (LLFF convention) as the test set.

## Usage

### 1. Train and evaluate (recommended)

`single_train.sh` runs training, evaluation (PSNR/SSIM/LPIPS + FPS), and metric summarization, then prints a comparison table:

```sh
# single scene on GPU 0
bash single_train.sh bathroom 0

# multiple scenes
bash single_train.sh sofa sponza 3

# whole categories / everything
bash single_train.sh synthetic/all 0
bash single_train.sh real/all 1
bash single_train.sh all 0 --test_iterations 30000

# explicit output root
bash single_train.sh real/desk 1 --model_path /data/experiments/hdr3dgs/desk
```

Positional arguments: one or more scene targets followed by the GPU id. Targets can be a plain synthetic scene name (`bear`), `synthetic/<scene>`, `real/<scene>`, `synthetic/all`, `real/all`, or `all`.

Useful options:

| Option | Meaning |
| --- | --- |
| `--model_path PATH` | Exact output directory for one scene; output root for `*/all` targets (default: `output/abl/<representation>-<activation>`) |
| `--retrain` | Train again even if `metrics_summary.json` already exists |
| `--python PATH` | Python executable (default: `python3` or `$PYTHON`) |
| `--fps_warmup N` | Warmup passes before FPS timing (default: 2) |
| `--fps_repeats N` | Timed FPS repeats (default: 5) |
| `--fps_views N` | Number of test views used for FPS timing (default: 8) |
| `--skip_render_save` | Do not save full EXR test-set renders |
| `--disable_tonemap_loss` | Train with the loss in linear space instead of tonemapped space |

All remaining options are forwarded to `train.py` (e.g. `--representation lcdgs --activation exp`). For `*/all` targets, results are written to `<model_path>/<synthetic|real>/<scene>/metrics_summary.json`; scenes with a complete summary are skipped by default and still included in the table.

### 2. Train only

```sh
python3 train.py --config config/bathroom.yaml --model_path output/bathroom --eval --test_iterations -1 --gpu_id 0

# synthetic vs. real only differ in the config path
python3 train.py --config config/real/desk.yaml --model_path output/desk --eval --test_iterations -1 --gpu_id 0

# representation / activation switches
python3 train.py --config config/bathroom.yaml --model_path output/bathroom_lcdgs --representation lcdgs --activation softplus
```

Key arguments: `--config` (YAML path), `--model_path` (output dir, required), `--eval` (hold out a test split), `--test_iterations`, `--save_iterations`, `--load_path` (resume/pretrained), `--gpu_id`, `--use_tonemap_loss {True,False}`, `--representation`, `--activation`.

### 3. Evaluate a trained model

```sh
python3 eval_fps.py --config config/bathroom.yaml --model_path output/bathroom --iteration -1 \
    --fps_warmup 2 --fps_repeats 5 --fps_views 8
```

Writes tonemapped metrics (PSNR/SSIM/LPIPS), FPS benchmarks, EXR test renders under `test_set_vis/`, and updates `metrics_summary.json`.

### 4. Render images (no metrics)

```sh
python3 render.py --model_path output/bathroom --iteration -1
```

Saves PNG renders and ground truth to `<model_path>/<train|test>/ours_<iteration>/{renders,gt}/`. Pass `--skip_train` / `--skip_test` to render only one split.

### 5. Print and export metrics

```sh
python3 metrics.py --model_paths output/bathroom output/abl/lcdgs-exp
```

Reads `metrics_summary.json` for each model directory, prints a summary, and writes `results.json`.

## Output structure

Training with `--model_path output/bathroom` produces:

```sh
output/bathroom/
  |--cfg_args                  # arguments used for this run
  |--log.txt                   # training log
  |--events.out.tfevents.*     # TensorBoard events (tensorboard --logdir output/bathroom)
  |--point_cloud/
  |   `--iteration_30000/
  |       `--point_cloud.ply   # trained gaussians
  |--input.ply                 # initial point cloud (copied at first run)
  |--cameras.json              # camera parameters (written at first run)
  |--test_set_vis/
  |   `--30000/*.exr           # HDR test renders, saved during eval
  |--metrics_summary.json      # PSNR/SSIM/LPIPS, FPS, memory, time, primitives
  |--results.json              # copy of the summary (written by metrics.py)
  |--test/ours_30000/          # PNG renders + gt (render.py)
  `--train/ours_30000/
```

## Configuration

Scene configs are YAML files whose keys override the built-in defaults (`arguments/__init__.py`). Key fields:

```yaml
scene: bathroom
source_path: data_hdr/synthetic/bathroom   # dataset root

iterations: 30_000
densify_from_iter: 600
densify_until_iter: 15_000
densify_grad_threshold: 0.00016
lambda_dssim: 0.2
random_background: False
```

The full set of tunable parameters (learning rates, densification, max gaussians, `use_tonemap_loss`, `llffhold`, `max_radiance`, ...) is defined in `arguments/__init__.py` (`ModelParams`, `OptimizationParams`, `PipelineParams`); every parameter can also be set on the command line, which takes precedence over the config file.

## Acknowledgement and Citation

This repository is built on top of [HDR-GS](https://arxiv.org/abs/2405.15125) and [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting), and experiments with the LCD-GS representation. If you use this code, please cite HDR-GS:

```bibtex
@inproceedings{hdr_gs,
  title={HDR-GS: Efficient High Dynamic Range Novel View Synthesis at 1000x Speed via Gaussian Splatting},
  author={Yuanhao Cai and Zihao Xiao and Yixun Liang and Minghan Qin and Yulun Zhang and Xiaokang Yang and Yaoyao Liu and Alan Yuille},
  booktitle={NeurIPS},
  year={2024}
}
```
