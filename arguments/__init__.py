#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

from argparse import ArgumentParser, Namespace
import ast
import sys
import os


def _normalize_token(value):
    return value.lower().replace("_", "").replace("-", "")


def normalize_representation(value):
    if value is None:
        return None
    normalized = _normalize_token(value)
    if normalized not in ("3dgs", "lcdgs"):
        raise ValueError(f"Unknown representation '{value}'. Expected one of: 3dgs, lcdgs")
    return normalized


def normalize_activation(value):
    if value is None:
        return None
    normalized = _normalize_token(value)
    aliases = {
        "exp": "exp",
        "softplus": "softplus",
        "relu": "relu",
    }
    if normalized not in aliases:
        raise ValueError(f"Unknown activation '{value}'. Expected one of: exp, softplus, relu")
    return aliases[normalized]


def cli_override_keys(argv):
    overrides = set()
    short_options = {"-s": "source_path", "-m": "model_path", "-i": "images",
                     "-r": "resolution", "-w": "white_background"}
    index = 0
    while index < len(argv):
        token = argv[index]
        if token == "--":
            break
        if token.startswith("--") and len(token) > 2:
            key = token[2:].split("=", 1)[0].replace("-", "_")
            overrides.add(key)
        elif token.split("=", 1)[0] in short_options:
            overrides.add(short_options[token.split("=", 1)[0]])
        index += 1
    return overrides


def apply_config_overrides(args, config, overrides):
    for key, value in config.items():
        if key not in overrides:
            setattr(args, key, value)
    return args


def resolve_representation(args):
    explicit = normalize_representation(getattr(args, "representation", None))
    return explicit if explicit is not None else "lcdgs"


def resolve_activation(args):
    explicit = normalize_activation(getattr(args, "activation", None))
    return explicit if explicit is not None else "exp"


class GroupParams:
    pass


class ParamGroup:
    def __init__(self, parser: ArgumentParser, name: str, fill_none: bool = False):
        group = parser.add_argument_group(name)
        for key, value in vars(self).items():
            shorthand = False
            if key.startswith("_"):
                shorthand = True
                key = key[1:]
            t = type(value)
            value = value if not fill_none else None
            arg_type = str if t is type(None) else t
            if shorthand:
                if t == bool:
                    group.add_argument("--" + key, ("-" + key[0:1]), nargs="?", const="True", default=value, type=str)
                else:
                    group.add_argument("--" + key, ("-" + key[0:1]), default=value, type=arg_type)
            else:
                if t == bool:
                    group.add_argument("--" + key, nargs="?", const="True", default=value, type=str)
                else:
                    group.add_argument("--" + key, default=value, type=arg_type)

    def extract(self, args):
        group = GroupParams()
        for arg in vars(args).items():
            if arg[0] in vars(self) or ("_" + arg[0]) in vars(self):
                setattr(group, arg[0], arg[1])
        return group


class ModelParams(ParamGroup): 
    def __init__(self, parser, sentinel: bool = False):
        self.sh_degree = 3
        self.luminance_sh_degree = 0
        # paper: rgb / (sum + 1e-6). neutral: exact normalization, grey where the sum is zero.
        self.chroma_norm = "neutral"
        self.scene = ""
        self._source_path = ""
        self._model_path = ""
        self._images = "exr"
        self._resolution = 2.0
        self._white_background = False
        self.data_device = "cuda"
        self.dataset_type = "real_llff"
        # Initialize Gaussians at the linear radiance of the SfM points, inverting the color activation.
        self.linear_init = False
        self.llffhold = 5
        # > 0: drop the test views and report on every val_hold-th training view (tuning runs).
        self.val_hold = 0
        self.eval = False

        self.render_video = True
        self.representation = None
        self.activation = None
        self.max_radiance = 1.0
        super().__init__(parser, "Loading Parameters", sentinel)

    def extract(self, args):
        g = super().extract(args)
        g.source_path = os.path.abspath(g.source_path)
        return g


class PipelineParams(ParamGroup):
    def __init__(self, parser):
        self.convert_SHs_python = True
        self.compute_cov3D_python = False
        self.debug = False
        super().__init__(parser, "Pipeline Parameters")


class OptimizationParams(ParamGroup):
    def __init__(self, parser):
        self.iterations = 30_000
        self.position_lr_init = 0.00016
        self.position_lr_final = 0.0000016
        self.position_lr_delay_mult = 0.01
        self.position_lr_max_steps = 30_000
        self.feature_lr = 0.0025
        self.opacity_lr = 0.05
        self.scaling_lr = 0.005
        self.rotation_lr = 0.001
        self.percent_dense = 0.01
        self.lambda_dssim = 0.2
        self.densification_interval = 100
        self.opacity_reset_interval = 3000
        self.densify_from_iter = 500
        self.densify_until_iter = 15_000
        self.densify_grad_threshold = 0.0002
        # A hard model-size budget.  It is enforced during densification, not
        # merely reported, so HDR losses cannot grow the representation without
        # bound.
        self.max_gaussians = 1_500_000
        self.random_background = False
        self.use_tonemap_loss = True

        self.luminance_lr = 0.05
        # Angular luminance coefficients. Negative: same as luminance_lr.
        self.luminance_sh_lr = -1.0
        self.luminance_warmup_iters = 0
        self.seed = 0
        super().__init__(parser, "Optimization Parameters")


def read_saved_model_args(model_path):
    path = os.path.join(model_path or "", "cfg_args")
    if not os.path.isfile(path):
        return {}
    with open(path, encoding="utf-8") as cfg_file:
        node = ast.parse(cfg_file.read(), mode="eval").body
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name) or node.func.id != "Namespace":
        raise ValueError(f"Invalid model configuration in {path}")
    return {kw.arg: ast.literal_eval(kw.value) for kw in node.keywords}


def get_combined_args(parser : ArgumentParser):
    args_cmdline = parser.parse_args()
    merged_dict = read_saved_model_args(args_cmdline.model_path)
    for k,v in vars(args_cmdline).items():
        if v != None:
            merged_dict[k] = v
    return Namespace(**merged_dict)
