import torch

from .modules.lpips import LPIPS

# One network per (net_type, version, device): building it reloads the backbone and the
# linear-layer weights, which is far slower than the forward pass that evaluation needs.
_criteria = {}


def lpips(x: torch.Tensor,
          y: torch.Tensor,
          net_type: str = 'alex',
          version: str = '0.1'):
    r"""Function that measures
    Learned Perceptual Image Patch Similarity (LPIPS).

    Arguments:
        x, y (torch.Tensor): the input tensors to compare.
        net_type (str): the network type to compare the features:
                        'alex' | 'squeeze' | 'vgg'. Default: 'alex'.
        version (str): the version of LPIPS. Default: 0.1.
    """
    key = (net_type, version, x.device)
    if key not in _criteria:
        _criteria[key] = LPIPS(net_type, version).to(x.device).eval()
    return _criteria[key](x, y)
