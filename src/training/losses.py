import torch
from torch import Tensor, nn


def l1_waveform_loss(prediction: Tensor, target: Tensor) -> Tensor:
    return nn.functional.l1_loss(prediction, target)


def multiresolution_stft_loss(
    prediction: Tensor,
    target: Tensor,
    fft_sizes: tuple[int, ...] = (512, 1024, 2048),
) -> Tensor:
    prediction = prediction.reshape(-1, prediction.shape[-1])
    target = target.reshape(-1, target.shape[-1])
    loss = prediction.new_zeros(())

    for fft_size in fft_sizes:
        hop = fft_size // 4
        window = torch.hann_window(fft_size, device=prediction.device)
        pred_spec = torch.stft(
            prediction,
            fft_size,
            hop_length=hop,
            window=window,
            return_complex=True,
            onesided=True,
        )
        target_spec = torch.stft(
            target,
            fft_size,
            hop_length=hop,
            window=window,
            return_complex=True,
            onesided=True,
        )
        pred_mag = torch.abs(pred_spec)
        target_mag = torch.abs(target_spec)
        loss = loss + nn.functional.l1_loss(pred_mag, target_mag)
        loss = loss + nn.functional.l1_loss(torch.log1p(pred_mag), torch.log1p(target_mag))

    return loss / len(fft_sizes)


def multiresolution_mss_loss(prediction: Tensor, target: Tensor) -> Tensor:
    waveform = l1_waveform_loss(prediction, target)
    spectral = multiresolution_stft_loss(prediction, target)
    return waveform + spectral