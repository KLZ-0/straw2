import timeit
from pathlib import Path
from typing import Any, Union

import numpy as np
import pandas as pd
import torch
import torchaudio
from torch import Tensor

from straw.npc.model import NeuralLPCPredictor


def compute_residuals_fast_chunked(model: NeuralLPCPredictor,
                                   waveform: torch.Tensor,
                                   device: torch.device = None,
                                   chunk_size: int = 4096) -> torch.Tensor:
    """
    Compute residuals in chunks of `chunk_size` windows to reduce peak memory.
    Ensures each chunk’s preds and true slices align perfectly.
    """
    model.eval()
    if device is None:
        device = next(model.parameters()).device
    waveform = waveform.to(device)
    order = model.order
    N = waveform.size(0)
    total_windows = N - order

    residuals = []
    with torch.no_grad():
        for start in range(0, total_windows, chunk_size):
            end = min(start + chunk_size, total_windows)
            window_count = end - start

            # Grab just enough samples for this chunk: window_count + order
            segment = waveform[start : end + order]  # shape: (window_count+order,)

            # Unfold to sliding windows; this yields (window_count+1, order), so slice off the last:
            windows = segment.unfold(0, order, 1)       # (window_count+1, order)
            windows = windows[:window_count]            # now (window_count, order)

            # Predict and align true samples
            preds = model(windows)                      # (window_count,)
            true  = waveform[order+start : order+start+window_count]  # (window_count,)

            residuals.append((true - preds).cpu())

    return torch.cat(residuals, dim=0)


def compute_prediction_fast_chunked(model: NeuralLPCPredictor,
                                    waveform: np.ndarray,
                                    device: torch.device = None,
                                    chunk_size: int = 4096,
                                    iscale: int = 2**15) -> np.ndarray:
    """
    Compute residuals in chunks of `chunk_size` windows to reduce peak memory.
    Ensures each chunk’s preds and true slices align perfectly.
    """
    waveform = torch.from_numpy(waveform.astype(np.float32)) / iscale

    model.eval()
    if device is None:
        device = next(model.parameters()).device
    waveform = waveform.to(device)
    order = model.order
    N = waveform.size(0)
    total_windows = N - order

    residuals = []
    with torch.no_grad():
        for start in range(0, total_windows, chunk_size):
            end = min(start + chunk_size, total_windows)
            window_count = end - start

            # Grab just enough samples for this chunk: window_count + order
            segment = waveform[start : end + order]  # shape: (window_count+order,)

            # Unfold to sliding windows; this yields (window_count+1, order), so slice off the last:
            windows = segment.unfold(0, order, 1)       # (window_count+1, order)
            windows = windows[:window_count]            # now (window_count, order)

            # Predict and align true samples
            preds = model(windows)                      # (window_count,)
            true = waveform[order+start : order+start+window_count]  # (window_count,)

            residuals.append(preds.cpu())

    return (torch.cat(residuals, dim=0) * iscale).numpy().round().astype(np.int16)


def compute_residuals_fast(model: NeuralLPCPredictor,
                           waveform: torch.Tensor,
                           device: torch.device = None,
                           return_preds: bool = False) -> Union[tuple[Tensor, Any], Tensor]:
    """
    Fast sliding-window batch residual computation using unfold.
    Produces bit-exact match to sample-by-sample method.

    Fix: drop the last unfolded window to match N-order windows.
    """
    model.eval()
    if device is None:
        device = next(model.parameters()).device
    waveform = waveform.to(device)
    order = model.order
    N = waveform.size(0)

    # Create sliding windows of length `order`
    x = waveform.unsqueeze(0).unsqueeze(0)               # (1,1,N)
    windows = x.unfold(dimension=2, size=order, step=1)  # (1,1,N-order+1,order)
    windows = windows[0, 0]                              # (N-order+1, order)
    # Drop the extra last window so count == N-order
    windows = windows[:-1]

    # Batch predict next samples
    with torch.no_grad():
        preds = model(windows)                            # (N-order,)

    # Compute residuals exactly as sample-by-sample
    true = waveform[order:]
    residuals = true - preds

    if return_preds:
        return residuals.cpu(), preds
    else:
        return residuals.cpu()


def compute_residuals(model: NeuralLPCPredictor, waveform: torch.Tensor, device: torch.device = None) -> torch.Tensor:
    """
    Compute residuals for a 1D waveform tensor using the NeuralLPCPredictor.

    Args:
        model: an instance of NeuralLPCPredictor (with loaded weights)
        waveform: 1D torch.Tensor of shape (N,), values in [-1,1]
        device: torch device or None (defaults to model's device)

    Returns:
        residuals: 1D torch.Tensor of shape (N - order,)
    """
    model.eval()
    if device is None:
        device = next(model.parameters()).device
    waveform = waveform.to(device)
    N = waveform.size(0)
    order = model.order
    residuals = torch.empty(N - order, device=device)

    with torch.no_grad():
        for i in range(order, N):
            past = waveform[i-order:i].unsqueeze(0)  # shape (1, order)
            pred = model(past)                      # shape (1,)
            residuals[i-order] = waveform[i] - pred.squeeze(0)

    return residuals.cpu()

def npc_compute_residual(df: pd.DataFrame, model: NeuralLPCPredictor):
    """
    Computes the residual from the given signal with quantized LPC coefficients
    :param df: input dfframe slice with columns [frame, qlp, shift]
    :return: the input dfframe slice with a [residual] column added
    """

    def wrap(dt: pd.DataFrame):
        # TODO: convert frames first in bulk
        frame_norm = torch.from_numpy(dt["frame"] / 2**15).to(torch.float32)
        resid = compute_residuals_fast(model, frame_norm, torch.device("cpu"))
        return (resid * 2**15).to(torch.int16).numpy()

    df["residual"] = df.apply(wrap, axis=1)

def _distplot(signal: np.ndarray):
    df = pd.DataFrame({
        "sample": [i for i in range(len(signal))],
        "Signal": ["Original" for _ in signal],
        "Value": signal,
    })

    from matplotlib import pyplot as plt
    import seaborn as sns

    sns.displot(df, x="Value", kde=True)
    plt.show()

def _run():
    # Example: load a FLAC file and compute residuals
    path = "inputs/maskoff_tone.wav"
    wav, sr = torchaudio.load(path)
    # Convert to mono and normalize
    wav = wav.mean(dim=0).squeeze().clamp(-1.0, 1.0)
    # Initialize model and load pretrained weights
    # model = NeuralLPCPredictor(order=16)
    # model.load_state_dict(torch.load("checkpoint_fulltrain100_o16_bs16384_10.pth")["model_state"])
    # model = NeuralLPCPredictor(order=32)
    # model.load_state_dict(torch.load("checkpoint_fulltrain100_o32_bs16384_4.pth")["model_state"])
    model = NeuralLPCPredictor(order=16)
    model.load_state_dict(torch.load("checkpoints/ami_alt2_o16_bs16384_20.pth")["model_state"])
    # model = NeuralLPCPredictor(order=16)
    # model.load_state_dict(torch.load("checkpoints/alt2_o16_bs16384_3.pth")["model_state"])

    # residuals = compute_residuals(model, wav)
    # residuals = compute_residuals_fast(model, wav)
    # residuals = compute_residuals_fast_chunked(model, wav)
    residuals, predictions = compute_residuals_fast(model, wav, return_preds=True)

    print(f"Computed {residuals.shape[0]} residuals from '{path}'")

    shift = 63
    samples = 160

    iscale = 2**15

    df = pd.DataFrame({
        "sample": [i for i in range(samples)] +
                  [i for i in range(samples)] +
                  [i for i in range(samples)] +
                  [i for i in range(samples)],
        "Signal": ["Original" for _ in range(samples)] +
                  ["Predicted" for _ in range(samples)] +
                  ["Residual" for _ in range(samples)] +
                  ["Residual" for _ in range(samples)],
        "value": np.concatenate([wav[shift + model.order:shift + model.order + samples]*iscale,
                                 predictions[shift:shift + samples]*iscale,
                                 residuals[shift:shift + samples]*iscale,
                                 residuals[shift:shift + samples]*iscale]),
        "type": ["Frame" for _ in range(samples * 3)] + ["Residual (scaled)" for _ in range(samples)]
    })

    from matplotlib import pyplot as plt
    import seaborn as sns

    s = sns.relplot(data=df, kind="line", col="type", col_wrap=1, hue="Signal", x="sample", y="value", height=2.5,
                    aspect=3, facet_kws={"sharey": False, "sharex": False})

    s.set_titles("{col_name}")
    s.set_xlabels("Sample")
    s.set_ylabels("Sample value (16-bit)")
    s.tight_layout()

    fig_dir = Path("figures")
    fig_dir.mkdir(exist_ok=True)
    plt.savefig(fig_dir / "nn_residual_comparison.pdf")
    plt.show()

    print(f"{residuals.var():.10f}")
    print(f"{residuals.abs().max():.10f}")
    print(f"{residuals.std():.10f}")

    # _distplot(residuals.numpy())

    # example_args = torch.randn(3, 20)
    # yhat = model(example_args)
    #
    # from torchviz import make_dot
    # make_dot(yhat, params=dict(list(model.named_parameters()))).render("rnn_torchviz", format="pdf")
    # plt.show()
    # print(model)


if __name__ == "__main__":
    start = timeit.default_timer()
    _run()
    stop = timeit.default_timer()
    print(f"DONE in {stop - start:.3f} s")
