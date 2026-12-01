# HDR-3DGS

A research codebase for high dynamic range (HDR) novel view synthesis based on 3D Gaussian Splatting (3DGS), extended from [HDR-GS](https://arxiv.org/abs/2405.15125). It supports multiple Gaussian color representations (SH color and LCD-GS luminance/chrominance decomposition), configurable luminance activation functions, and a unified training/evaluation pipeline that reports tonemapped PSNR/SSIM/LPIPS, rendering FPS, peak GPU memory, and training time.

## Features

- **HDR supervision**: scenes are trained against linear HDR (`.exr`) images; the loss is computed in mu-law tonemapped space (configurable via `use_tonemap_loss`).
- **Two representations** (`--representation`):
  - `3dgs` — SH-based color field in 3DGS.
  - `lcdgs` — LCD-GS style decomposition into a luminance part plus color, which the activation is applied to.
- **Luminance activations** (`--activation`): `exp` (default), `softplus`, `relu`.
- **Directional luminance** (`--luminance_sh_degree 0-5`, `lcdgs` only): the luminance gets its own SH expansion, independent of the chromaticity SH degree (`--sh_degree`). `--chroma_norm paper|neutral` selects the chromaticity normalization (`paper`: `rgb / (sum + 1e-6)`; `neutral`, the default: exact normalization, grey at zero mass).
- **Real captures**: COLMAP cameras may be `PINHOLE`, `SIMPLE_PINHOLE` or `SIMPLE_RADIAL`; off-center principal points and radial distortion are resampled to a centered pinhole on load, and EXRs may be an integer downsampling of the COLMAP frame. `dng_to_exr.py` converts Apple ProRAW DNGs to scene-linear EXRs.
- **Config-driven**: every scene is fully described by a YAML file under `config/`; command-line flags override config values.
- **One-command pipeline**: `single_train.sh` trains, evaluates, benchmarks FPS, and prints a comparable per-scene metric table (including a mean row).
- **Full metrics**: tonemapped PSNR/SSIM/LPIPS on the test split (each image normalized by its own peak, as in HDR-GS), plus shared-exposure PSNR/SSIM/LPIPS, luminance PSNR and chromaticity angle that keep brightness errors visible, FPS benchmark (warmup + repeated timing), peak training memory, training time, and primitive count, saved to `metrics_summary.json`.
- **TensorBoard** logging of loss, number of gaussians, per-iteration time, learning rate, and evaluation metrics.

## Installation

Requires an NVIDIA GPU with CUDA. We recommend [Conda](https://docs.conda.io/en/latest/miniconda.html):

```sh
# clone with submodules (diff-gaussian-rasterization, simple-knn)
git clone https://github.com/prinasi/LCD-GS.git --recursive
cd HDR-3DGS

# if submodules were not fetched at clone time
git submodule update --init --recursive

# create the environment (torch 2.3.0+cu118 / python 3.10 / CUDA 11.8 wheels)
conda env create --file environment.yml
conda activate lcdgs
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

The scene loader reads camera poses and the initial point cloud from `sparse/0/` (`.bin`, or `.txt` as a fallback) and loads the HDR images from `exr/` (the `images/` folder is not used for supervision; `--images <folder>` selects another HDR folder such as `exr_linear`). An EXR of `name.png` / `name_0.png` in COLMAP is looked up as `exr/name.exr`. Negative values (below the black level of raw captures) are clamped to zero. If `points3D.ply` is missing it is generated automatically from `points3D.bin`. With `--eval`, the views are split into train/test by taking every `llffhold`-th view (LLFF convention) as the test set.

The data does not have to live inside the repository: `data_hdr` may be a symlink, or `single_train.sh --data_root /path/to/data_hdr` (or `DATA_ROOT=/path/to/data_hdr`) reads every scene from `<data_root>/<synthetic|real>/<scene>`.

#### Adding your own real capture

1. Reconstruct the scene with COLMAP from LDR images (e.g. the camera JPEGs/PNGs) and put the model in `<scene>/sparse/0`. Undistorted `PINHOLE` cameras (`colmap image_undistorter`) are the safest choice; `SIMPLE_RADIAL`/`SIMPLE_PINHOLE` models are resampled on load.
2. Put one linear HDR `.exr` per view in `<scene>/exr/`, with the same geometry as `sparse/0` (same size, or an integer downsampling of it). For Apple ProRAW: `python dng_to_exr.py <scene> --output exr` (reads `<scene>/raw/*.dng`, needs `pip install tifffile imagecodecs`). If the images were undistorted for COLMAP, undistort the EXRs the same way.
3. Copy a config, e.g. `cp config/real/desk.yaml config/real/<scene>.yaml`, and set `scene` and `source_path`.
4. `bash single_train.sh real/<scene> 0` (the new config is picked up automatically, also by `real/all`).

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

# data outside the repository, called from any directory
bash /path/to/LCD-GS/single_train.sh real/all 0 --data_root /data/data_hdr

# LCD-GS with directional luminance (the "joint" setting of the HPC experiments)
bash single_train.sh synthetic/all 0 --sh_degree 1 --luminance_sh_degree 1 --activation softplus --chroma_norm paper
```

Positional arguments: one or more scene targets followed by the GPU id. Targets can be a plain synthetic scene name (`bear`), `synthetic/<scene>`, `real/<scene>`, `synthetic/all`, `real/all`, or `all`.

Useful options:

| Option | Meaning |
| --- | --- |
| `--model_path PATH` | Exact output directory for one scene; output root for `*/all` targets (default: `output/abl/<representation>-<activation>`) |
| `--data_root PATH` | Read scenes from `PATH/<synthetic\|real>/<scene>` instead of the config's `source_path` (default: `$DATA_ROOT` if set) |
| `--source_path PATH` | Dataset directory of a single scene |
| `--retrain` | Train again even if `metrics_summary.json` already exists |
| `--python PATH` | Python executable (default: `python3` or `$PYTHON`) |
| `--fps_warmup N` | Warmup passes before FPS timing (default: 2) |
| `--fps_repeats N` | Timed FPS repeats (default: 5) |
| `--fps_views N` | Number of test views used for FPS timing (default: 8) |
| `--skip_render_save` | Do not save full EXR test-set renders |
| `--disable_tonemap_loss` | Train with the loss in linear space instead of tonemapped space |

All remaining options are forwarded to `train.py` (e.g. `--representation lcdgs --activation exp`) and to `eval_fps.py`, which ignores the training-only ones such as `--test_iterations`. For `*/all` targets, results are written to `<model_path>/<synthetic|real>/<scene>/metrics_summary.json`; scenes with a complete summary are skipped by default and still included in the table. A scene whose data is missing or whose training/evaluation fails is reported, the remaining scenes still run, and the script exits non-zero at the end.

The script can be called from any directory: relative `--model_path`, `--data_root` and `--source_path` are taken relative to the calling directory, the configs' `source_path` relative to the repository. Without `--model_path`, results go to `output/abl/<representation>-<activation>[-sh<N>-lum<M>-warmup<K>]` in the repository.

### 2. Train only

```sh
python3 train.py --config config/bathroom.yaml --model_path output/bathroom --eval --test_iterations -1 --gpu_id 0

# synthetic vs. real only differ in the config path
python3 train.py --config config/real/desk.yaml --model_path output/desk --eval --test_iterations -1 --gpu_id 0

# representation / activation switches
python3 train.py --config config/bathroom.yaml --model_path output/bathroom_lcdgs --representation lcdgs --activation softplus
```

Key arguments: `--config` (YAML path), `--model_path` (output dir, required), `--source_path` (overrides the config), `--images` (HDR folder, default `exr`), `--eval` (hold out a test split), `--test_iterations`, `--save_iterations`, `--load_path` (resume/pretrained), `--gpu_id`, `--use_tonemap_loss {True,False}`, `--representation`, `--activation`, `--sh_degree`, `--luminance_sh_degree`, `--chroma_norm {neutral,paper}`, `--seed`.

Further LCD-GS options: `--luminance_sh_lr` (learning rate of the directional luminance coefficients, default: `luminance_lr`), `--luminance_warmup_iters N` (first N steps fit only the RGB sum), `--linear_init True` (initialize the Gaussians at the linearized SfM colors instead of a constant), `--val_hold N` (tuning split: drop the test views and report on every N-th training view).

### 3. Evaluate a trained model

```sh
python3 eval_fps.py --config config/bathroom.yaml --model_path output/bathroom --iteration -1 \
    --fps_warmup 2 --fps_repeats 5 --fps_views 8
```

Writes tonemapped metrics (PSNR/SSIM/LPIPS), FPS benchmarks, EXR test renders under `test_set_vis/`, and updates `metrics_summary.json`. The architecture (`representation`, `activation`, `chroma_norm`, SH degrees) is always taken from the model's `cfg_args`.

`psnr`/`ssim`/`lpips` follow HDR-GS: render and ground truth are each divided by their own peak (when the ground truth exceeds 1) and mu-law tonemapped. `*_shared_exposure` use one exposure for both, `psnr_luminance` compares the RGB sums and `chroma_angle_deg` the RGB directions, so brightness and color errors stay visible; per-view values are under `test_views`. LPIPS uses the bundled `lpipsPyTorch` (AlexNet, v0.1, as in 3DGS) on the tonemapped `[0, 1]` images; its weights are downloaded into the torch hub cache on first use.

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

### 6. White balance a trained LCD-GS model

```sh
python3 white_balance.py -m output/abl/lcdgs-softplus/synthetic/bathroom --temperatures 3000 8000 --gains 1.2 1.0 0.8 --mode both
```

Renders linear EXRs with a chromaticity edit that keeps each Gaussian's RGB sum (`--mode preserve`) and/or plain channel gains (`--mode gain`). See the docstring of `white_balance.py`.

### 7. Tests

```sh
python3 -m unittest discover -s tests
```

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

The full set of tunable parameters (learning rates, densification, max gaussians, `use_tonemap_loss`, `llffhold`, ...) is defined in `arguments/__init__.py` (`ModelParams`, `OptimizationParams`, `PipelineParams`); every parameter can also be set on the command line, which takes precedence over the config file.

## Acknowledgement and Citation

This repository is built on top of [HDR-GS](https://arxiv.org/abs/2405.15125), and we thank for their excellent work!
