# SIBR Core (Linux-only, vendored)

**SIBR** is a System for Image-Based Rendering, built around the *sibr-core* and several *Projects*.

This copy is **vendored** into the HDR-3DGS repository from
[`https://gitlab.inria.fr/sibr/sibr_core.git`](https://gitlab.inria.fr/sibr/sibr_core)
at commit `0103f7fd75deb0f392c339c74a4ec1cf728e31d1` and is **Linux-only** (Windows support has been removed). It carries local modifications for:

- Linux builds (CMake, Boost 1.85, FFmpeg modern API, offscreen/EGL guards)
- HDR-3DGS features: SH3 default, `3dgs`/`lcdgs` representations, `exp`/`softplus`/`relu` activations, mu-law tonemapping, attribute-based PLY loading with a `lum` field, and a CUDA per-view color evaluation matching the Python training code.

If you use SIBR in a publication, please cite:

```
@misc{sibr2020,
   author       = "Bonopera, Sebastien and Esnault, Jerome and Prakash, Siddhant and Rodriguez, Simon and Thonat, Theo and Benadel, Mehdi and Chaurasia, Gaurav and Philip, Julien and Drettakis, George",
   title        = "sibr: A System for Image Based Rendering",
   year         = "2020",
   url          = "https://gitlab.inria.fr/sibr/sibr_core"
}
```

## Build (Linux, from source)

Requirements (install into your Conda environment, e.g. `hdr_gs`/`3dgs`):

```sh
conda install -c conda-forge cmake ninja assimp libopencv "embree=3" glfw glew boost-cpp eigen ffmpeg gtk3 glib expat pkg-config glm
```

Build (only the Gaussian viewer project is required):

```sh
export CUDACXX=/usr/local/cuda/bin/nvcc        # adjust to your CUDA toolkit
cmake -S SIBR_viewers -B SIBR_viewers/build -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_PREFIX_PATH="$CONDA_PREFIX" \
    -DASSIMP_DIR="$CONDA_PREFIX" \
    -DFFMPEG_DIR="$CONDA_PREFIX" \
    -DOpenCV_DIR="$CONDA_PREFIX/lib/cmake/opencv4" \
    -DBUILD_DOCUMENTATION=OFF \
    -DBUILD_IBR_DATASET_TOOLS=OFF -DBUILD_IBR_ULR=OFF \
    -DBUILD_IBR_REMOTE=OFF -DBUILD_IBR_GAUSSIANVIEWER=ON
cmake --build SIBR_viewers/build --target SIBR_gaussianViewer_app -j
```

The binary is installed at `SIBR_viewers/install/bin/SIBR_gaussianViewer_app`.

If the CUDA rasterizer cannot be fetched during configure (network restrictions), point CMake at a local checkout with `-DSIBR_CUDA_RASTERIZER_SOURCE_DIR=/path/to/CudaRasterizer`.

## Run

```sh
SIBR_viewers/install/bin/SIBR_gaussianViewer_app \
    --model-path output/bathroom \
    --representation lcdgs --activation relu --no_interop
```

`--representation` and `--activation` override the `cfg_args` stored with the model
(needed for legacy checkpoints that lack these fields). On a headless machine run
inside `xvfb-run`; the offscreen (`--offscreen`) rendering path is not supported
with GLFW < 3.5 on NVIDIA-only EGL setups.

## Troubleshooting

- **CMake can't find ASSIMP/OpenCV/GLFW**: make sure the build is configured inside
  an activated Conda environment so `$CONDA_PREFIX` resolves to it.
- **`GLX: Failed to create context: GLXBadFBConfig` under Xvfb**: software rasterizers
  (llvmpipe) only provide OpenGL core profiles above 2.1; the viewer falls back
  from `4.5 compat` to `4.5 core` automatically. Real NVIDIA/AMD GLX drivers expose
  the compatibility profile and are used as-is.
