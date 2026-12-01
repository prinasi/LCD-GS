"""Render white-balanced HDR (.exr) views of a trained LCD-GS model without retraining.

Chromaticity edit applied after SH evaluation during rendering (per primitive n, view v):

    chi'_n(v) = (w * chi_n(v)) / sum_c w_c chi_n^c(v),    c'_n(v) = L_n chi'_n(v)        (--mode preserve)

which changes channel ratios while keeping the primitive's RGB sum L_n.  The standard
gain-based white balance c'_n(v) = w * c_n(v) (no RGB-sum preservation) is --mode gain.

Channel gains w = (w_R, w_G, w_B) are given in the model's linear RGB space, either explicitly
(--gains) or derived from a target colour temperature (--temperatures).  A temperature T gives
w = rgb(T) / rgb(T_ref), normalized to w_G = 1, where rgb(T) is the Planckian-locus white point
in linear sRGB/Rec.709 primaries (assumed to be the scene's linear RGB space).  T < T_ref looks
warmer (more red), T > T_ref cooler (more blue); T = T_ref is the identity.

Example:
    python white_balance.py -m output/abl/lcdgs-softplus/synthetic/bathroom \
        --temperatures 3000 4500 8000 12000 --gains 1.2 1.0 0.8 --mode both

Outputs (linear HDR, float32 EXR, same scale as eval_fps.py test renders):
    <out_dir>/original/<view>.exr
    <out_dir>/<mode>/<variant>/<view>.exr
    <out_dir>/variants.json      gains, modes and numerical checks for every variant
"""

import json
import os
from argparse import ArgumentParser

import numpy as np
import pyexr
import torch
from tqdm import tqdm

from arguments import ModelParams, PipelineParams, get_combined_args, resolve_activation, resolve_representation
from gaussian_renderer import render
from scene import Scene, GaussianModel
from utils.general_utils import safe_state

# CIE XYZ -> linear sRGB (Rec.709 primaries, D65).
XYZ_TO_LINEAR_SRGB = np.array([
    [3.2404542, -1.5371385, -0.4985314],
    [-0.9692660, 1.8760108, 0.0415560],
    [0.0556434, -0.2040259, 1.0572252],
])


def planckian_xy(temperature):
    """CIE 1931 xy of a blackbody (Kim et al. 2002 cubic-spline fit, valid for 1667-25000 K)."""
    t = float(temperature)
    if not 1667.0 <= t <= 25000.0:
        raise ValueError(f"Colour temperature {t} K outside the supported range [1667, 25000] K")
    if t <= 4000.0:
        x = -0.2661239e9 / t**3 - 0.2343589e6 / t**2 + 0.8776956e3 / t + 0.179910
    else:
        x = -3.0258469e9 / t**3 + 2.1070379e6 / t**2 + 0.2226347e3 / t + 0.240390
    if t <= 2222.0:
        y = -1.1063814 * x**3 - 1.34811020 * x**2 + 2.18555832 * x - 0.20219683
    elif t <= 4000.0:
        y = -0.9549476 * x**3 - 1.37418593 * x**2 + 2.09137015 * x - 0.16748867
    else:
        y = 3.0817580 * x**3 - 5.87338670 * x**2 + 3.75112997 * x - 0.37001483
    return x, y


def temperature_gains(temperature, reference=6504.0):
    """Channel gains w moving the white point from `reference` to `temperature` (w_G = 1)."""
    def white_rgb(t):
        x, y = planckian_xy(t)
        xyz = np.array([x / y, 1.0, (1.0 - x - y) / y])
        return XYZ_TO_LINEAR_SRGB @ xyz

    gains = white_rgb(temperature) / white_rgb(reference)
    if np.any(gains <= 0):
        raise ValueError(f"Non-positive gains {gains} for {temperature} K")
    return gains / gains[1]


def build_variants(args):
    variants = []
    for t in args.temperatures or []:
        variants.append({
            "name": f"T{int(round(t))}K",
            "gains": temperature_gains(t, args.reference_temperature).tolist(),
            "temperature_K": float(t),
            "reference_temperature_K": float(args.reference_temperature),
        })
    for g in args.gains or []:
        g = np.asarray(g, dtype=np.float64)
        if np.any(g <= 0):
            raise ValueError(f"Gains must be positive, got {g.tolist()}")
        variants.append({"name": "gains_" + "_".join(f"{v:.3f}" for v in g), "gains": g.tolist()})
    if not variants:
        raise ValueError("Specify at least one of --temperatures or --gains")
    modes = ["preserve", "gain"] if args.mode == "both" else [args.mode]
    return [dict(v, mode=m) for m in modes for v in variants]


def select_views(scene, split, names):
    views = []
    if split in ("test", "all"):
        views += scene.getTestCameras()
    if split in ("train", "all"):
        views += scene.getTrainCameras()
    if names:
        wanted = set(names)
        views = [v for v in views if v.image_name in wanted]
        missing = wanted - {v.image_name for v in views}
        if missing:
            raise ValueError(f"Views not found in split '{split}': {sorted(missing)}")
    if not views:
        raise ValueError("No views selected")
    return views


def save_exr(path, image, max_radiance):
    pyexr.write(path, (image.permute(1, 2, 0).float().cpu().numpy() * max_radiance).astype(np.float32))


def main():
    parser = ArgumentParser(description="Chromaticity-based white balance of a trained LCD-GS scene (EXR output)")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--temperatures", nargs="+", type=float, default=None,
                        help="Target colour temperatures in K (1667-25000); lower = warmer")
    parser.add_argument("--reference_temperature", type=float, default=6504.0,
                        help="Colour temperature mapped to identity gains (default 6504 K)")
    parser.add_argument("--gains", nargs=3, type=float, action="append", metavar=("W_R", "W_G", "W_B"),
                        help="Explicit linear-RGB channel gains; may be repeated")
    parser.add_argument("--mode", choices=["preserve", "gain", "both"], default="preserve",
                        help="preserve: RGB-sum-preserving chromaticity edit (Eq. rev:chromaticity); "
                             "gain: standard c' = w * c; both: write both")
    parser.add_argument("--split", choices=["test", "train", "all"], default="test")
    parser.add_argument("--views", nargs="+", default=None, help="Only these image names, e.g. 4 9 (test views are every llffhold-th view)")
    parser.add_argument("--out_dir", default=None, help="Default: <model_path>/white_balance/ours_<iter>")
    parser.add_argument("--quiet", action="store_true")
    args = get_combined_args(parser)
    for key in ("temperatures", "gains", "views", "out_dir"):  # get_combined_args drops None-valued CLI args
        setattr(args, key, getattr(args, key, None))
    args.representation = resolve_representation(args)
    args.activation = resolve_activation(args)
    args.eval = True  # keep the train/test split used for training and evaluation

    variants = build_variants(args)
    if args.representation != "lcdgs" and any(v["mode"] == "preserve" for v in variants):
        raise ValueError("--mode preserve needs an lcdgs model; use --mode gain for 3dgs")

    safe_state(args.quiet)
    dataset, pipe = model.extract(args), pipeline.extract(args)
    print(f"White balancing {dataset.model_path} (representation={dataset.representation}, "
          f"activation={dataset.activation}, sh_degree={dataset.sh_degree})")

    with torch.no_grad():
        gaussians = GaussianModel(dataset.sh_degree, representation=dataset.representation, activation=dataset.activation,
                                  chroma_norm=getattr(dataset, "chroma_norm", None) or "neutral")
        scene = Scene(dataset, gaussians, load_iteration=args.iteration, shuffle=False)
        background = torch.tensor([1, 1, 1] if dataset.white_background else [0, 0, 0], dtype=torch.float32, device="cuda")
        views = select_views(scene, args.split, args.views)
        out_dir = args.out_dir or os.path.join(dataset.model_path, "white_balance", f"ours_{scene.loaded_iter}")
        os.makedirs(os.path.join(out_dir, "original"), exist_ok=True)
        for v in variants:
            v["dir"] = os.path.join(v["mode"], v["name"])
            v["max_rel_rgb_sum_error"] = 0.0  # preserve: |sum(c') - sum(c)| / sum(c) per pixel
            v["max_rel_gain_error"] = 0.0     # gain: |c' - w*c| / (w*c) per pixel
            os.makedirs(os.path.join(out_dir, v["dir"]), exist_ok=True)

        for view in tqdm(views, desc="Rendering views"):
            original = render(view, gaussians, pipe, background, iteration=scene.loaded_iter)["render"]
            save_exr(os.path.join(out_dir, "original", f"{view.image_name}.exr"), original, dataset.max_radiance)
            orig_sum = original.sum(dim=0)
            valid = orig_sum > 1e-4
            for v in variants:
                w = torch.tensor(v["gains"], dtype=torch.float32, device="cuda")
                edited = render(view, gaussians, pipe, background, iteration=scene.loaded_iter,
                                chroma_gains=w, preserve_rgb_sum=(v["mode"] == "preserve"))["render"]
                save_exr(os.path.join(out_dir, v["dir"], f"{view.image_name}.exr"), edited, dataset.max_radiance)
                if valid.any():
                    if v["mode"] == "preserve":
                        err = ((edited.sum(dim=0) - orig_sum).abs() / orig_sum)[valid].max().item()
                        v["max_rel_rgb_sum_error"] = max(v["max_rel_rgb_sum_error"], err)
                    else:
                        target = original * w.view(3, 1, 1)
                        mask = valid.unsqueeze(0).expand_as(target) & (target > 1e-4)
                        err = ((edited - target).abs() / target)[mask].max().item()
                        v["max_rel_gain_error"] = max(v["max_rel_gain_error"], err)

    summary = {
        "model_path": dataset.model_path,
        "iteration": int(scene.loaded_iter),
        "representation": dataset.representation,
        "activation": dataset.activation,
        "sh_degree": dataset.sh_degree,
        "resolution": dataset.resolution,
        "split": args.split,
        "views": [v.image_name for v in views],
        "max_radiance": dataset.max_radiance,
        "rgb_space_assumption": "linear sRGB / Rec.709 primaries (only used to convert temperatures to gains)",
        "variants": [{k: val for k, val in v.items()} for v in variants],
    }
    with open(os.path.join(out_dir, "variants.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Wrote {len(views)} view(s) x {len(variants) + 1} variant(s) to {out_dir}")
    for v in variants:
        check = (f"max rel. RGB-sum error {v['max_rel_rgb_sum_error']:.2e}" if v["mode"] == "preserve"
                 else f"max rel. error vs w*c {v['max_rel_gain_error']:.2e}")
        print(f"  {v['dir']:<34} w = ({', '.join(f'{g:.4f}' for g in v['gains'])})  {check}")


if __name__ == "__main__":
    main()
