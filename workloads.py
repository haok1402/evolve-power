"""Fixed random-data workloads used by the frozen schedule split."""

from functools import partial

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


def random_tensor(shape, device="cuda"):
    return torch.randn(shape, device=device, dtype=torch.bfloat16)


def gemm():
    a = random_tensor((4096, 4096))
    b = random_tensor((4096, 4096)).T
    out = torch.empty_like(a)
    return partial(torch.mm, a, b, out=out)


def attention():
    shape = (1, 16, 2048, 128)
    q, k, v = (random_tensor(shape) for _ in range(3))

    def run():
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            return F.scaled_dot_product_attention(q, k, v, is_causal=True)

    return run


def norm():
    data = random_tensor((4096, 4096))
    weight = random_tensor((4096,))
    bias = random_tensor((4096,))
    return partial(F.layer_norm, data, (4096,), weight, bias)


def elementwise():
    data = random_tensor((4096, 4096))
    other = torch.randn_like(data)
    out = torch.empty_like(data)
    return partial(torch.mul, data, other, out=out)


def hbm_copy():
    source = random_tensor((128 << 20,))
    dest = torch.empty_like(source)
    return partial(dest.copy_, source, non_blocking=True)


def host_copy(to_device):
    shape = (16 << 20,)
    host = torch.empty(shape, dtype=torch.bfloat16, pin_memory=True).normal_()
    device = random_tensor(shape)
    dest, source = (device, host) if to_device else (host, device)
    return partial(dest.copy_, source, non_blocking=True)


LOCAL_OPERATIONS = {
    "gemm": gemm,
    "attention": attention,
    "norm": norm,
    "elementwise": elementwise,
    "hbm_copy": hbm_copy,
    "h2d": partial(host_copy, True),
    "d2h": partial(host_copy, False),
}
