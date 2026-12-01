"""Convert Apple ProRAW (LinearRaw) DNG captures to scene-linear EXR files for HDR-3DGS.

    pip install tifffile imagecodecs
    python dng_to_exr.py data_hdr/real/computer            # raw/*.dng -> exr_linear/*.exr

Applied: the linearization table (10-bit codes -> linear), black/white level, the DNG camera matrix to
linear BT.709 at the as-shot white, the frame's BaselineExposure relative to the scene median, and an area
average. Not applied: ProfileToneCurve, ProfileGainTableMap (local tone map), sRGB encoding, clipping.
Negative values (noise and out-of-gamut colors) are kept; the dataset reader clamps them.
"""
import argparse
import glob
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

BRADFORD = np.array([[.8951, .2664, -.1614], [-.7502, 1.7135, .0367], [.0389, -.0685, 1.0296]])
D65 = np.array([.95047, 1.0, 1.08883])
XYZ_TO_BT709 = np.array([[3.2404542, -1.5371385, -.4985314],
                         [-.9692660, 1.8760108, .0415560],
                         [.0556434, -.2040259, 1.0572252]])


def cct(xyz):
    """McCamy correlated color temperature."""
    x, y = xyz[0] / xyz.sum(), xyz[1] / xyz.sum()
    n = (x - .3320) / (.1858 - y)
    return 449 * n ** 3 + 3525 * n ** 2 + 6823.3 * n + 5520.33


def camera_to_bt709(matrix1, matrix2, analog_balance, neutral, temp1=2856.0, temp2=6504.0):
    """DNG camera RGB -> linear BT.709 (D65), scaled so that the as-shot neutral maps to equal RGB = 1."""
    neutral = np.asarray(neutral, float)
    weight = 0.5  # of matrix1 (the warmer illuminant)
    for _ in range(50):
        to_camera = np.diag(analog_balance) @ (weight * matrix1 + (1 - weight) * matrix2)
        white = np.linalg.solve(to_camera, neutral)
        white = white / white[1]
        temp = np.clip(cct(white), temp1, temp2)
        new = (1 / temp - 1 / temp2) / (1 / temp1 - 1 / temp2)
        if abs(new - weight) < 1e-9:
            break
        weight = new
    adapt = np.linalg.solve(BRADFORD, np.diag((BRADFORD @ D65) / (BRADFORD @ white)) @ BRADFORD)
    matrix = XYZ_TO_BT709 @ adapt @ np.linalg.inv(to_camera)
    return matrix / (matrix @ neutral)[1]


def read_dng(path):
    """Return (linear camera RGB in [0, 1], camera-to-BT.709 matrix, BaselineExposure in stops)."""
    import tifffile
    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        tags = page.tags
        if int(page.photometric) != 34892 or page.samplesperpixel != 3:
            raise ValueError(f"{path}: expected a demosaiced LinearRaw DNG")
        codes = page.asarray()

        def pick(name):
            pairs = np.array(tags[name].value, float).reshape(-1, 2)  # numerator, denominator
            return pairs[:, 0] / pairs[:, 1]

        table = np.array(tags["LinearizationTable"].value, np.float32) if "LinearizationTable" in tags else None
        linear = codes.astype(np.float32) if table is None else table[codes]
        black = np.array(tags["BlackLevel"].value, float).reshape(-1) if "BlackLevel" in tags else np.zeros(1)
        if len(black) == 6:  # rationals
            black = black[::2] / black[1::2]
        black = black.astype(np.float32)
        white = np.array(tags["WhiteLevel"].value, np.float32).reshape(-1)
        linear = (linear - black) / (white - black)
        matrix = camera_to_bt709(pick("ColorMatrix1").reshape(3, 3), pick("ColorMatrix2").reshape(3, 3),
                                 pick("AnalogBalance"), pick("AsShotNeutral"))
        return linear, matrix, float(pick("BaselineExposure")[0])


def baseline_exposure(path):
    import tifffile
    with tifffile.TiffFile(path) as tif:
        value = tif.pages[0].tags["BaselineExposure"].value
        return value[0] / value[1]


def convert(job):
    import pyexr
    path, out, reference, factor = job
    linear, matrix, exposure = read_dng(path)
    if factor > 1:
        rows, cols = linear.shape[0] // factor * factor, linear.shape[1] // factor * factor
        linear = linear[:rows, :cols].reshape(rows // factor, factor, cols // factor, factor, 3).mean((1, 3))
    image = (linear @ matrix.T.astype(np.float32)) * np.float32(2.0 ** (exposure - reference))
    pyexr.write(out, image.astype(np.float32), precision=pyexr.HALF)
    return os.path.basename(path), exposure, float((linear.max(2) >= 0.98).mean()), float((image < 0).any(2).mean()), float(image.max())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scene")
    parser.add_argument("--output", default="exr_linear", help="folder created inside the scene")
    parser.add_argument("--factor", type=int, default=2, help="area-average downsampling (linear)")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    files = sorted(glob.glob(os.path.join(args.scene, "raw", "*.dng")))
    if not files:
        parser.error(f"no raw/*.dng in {args.scene}")
    out_dir = os.path.join(args.scene, args.output)
    os.makedirs(out_dir, exist_ok=True)
    exposures = [baseline_exposure(f) for f in files]
    reference = float(np.median(exposures))
    jobs = [(f, os.path.join(out_dir, os.path.splitext(os.path.basename(f))[0] + ".exr"), reference, args.factor) for f in files]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(convert, jobs))
    with open(os.path.join(out_dir, "conversion.json"), "w", encoding="utf-8") as handle:
        json.dump({"reference_baseline_exposure": reference, "factor": args.factor, "space": "linear BT.709, D65",
                   "frames": [dict(zip(("file", "baseline_exposure", "near_saturated", "negative", "max"), r)) for r in rows]},
                  handle, indent=1)
    print(f"{args.scene}: {len(rows)} frames, reference BE {reference:.3f}, max {max(r[4] for r in rows):.3f}, "
          f"near-saturated {max(r[2] for r in rows):.2e}, negative pixels {np.mean([r[3] for r in rows]):.3f}")


if __name__ == "__main__":
    main()
