import torch
from torch import Tensor


def si_sdr(prediction: Tensor, target: Tensor, eps: float = 1e-8) -> Tensor:
    """Compute scale-invariant SDR, in dB, for [batch, stems, channels, samples]."""
    prediction = prediction.reshape(prediction.shape[0], -1)
    target = target.reshape(target.shape[0], -1)

    target_energy = torch.sum(target * target, dim=-1, keepdim=True)
    scale = torch.sum(prediction * target, dim=-1, keepdim=True) / (target_energy + eps)
    projection = scale * target
    noise = prediction - projection

    return 10 * torch.log10(
        (torch.sum(projection * projection, dim=-1) + eps)
        / (torch.sum(noise * noise, dim=-1) + eps)
    )