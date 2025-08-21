import sys
import timeit
from multiprocessing import Pool, cpu_count
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch

from straw import Encoder, Decoder
from straw.npc import NeuralLPCPredictor
from straw.npc.predict import compute_prediction_fast_chunked


def fbl(bits_val):
    """Format bytes for LaTeX"""
    return f"{bits_val}"

    if bits_val == 0:
        return r"0\,B"

    vals = ["B", "KiB", "MiB", "GiB"]
    vp = 0
    head_val = bits_val / 8
    while head_val > 2**10:
        vp += 1
        head_val /= 2**10

    val_str = f"{head_val:.2f}".rstrip(".00")
    return val_str + r"\," + vals[vp]


class Stats:
    nn_bits_resid: int
    nn_bits_coeff: int
    nn_bits_warmup: int
    nn_bits_total: int
    lpc_bits_resid: int
    lpc_bits_coeff: int
    lpc_bits_warmup: int
    lpc_bits_total: int

    def to_series(self) -> pd.Series:
        return pd.Series({
            "nn_bits_resid": self.nn_bits_resid,
            "nn_bits_coeff": self.nn_bits_coeff,
            "nn_bits_warmup": self.nn_bits_warmup,
            "nn_bits_total": self.nn_bits_total,
            "lpc_bits_resid": self.lpc_bits_resid,
            "lpc_bits_coeff": self.lpc_bits_coeff,
            "lpc_bits_warmup": self.lpc_bits_warmup,
            "lpc_bits_total": self.lpc_bits_total,
        })

    def __str__(self):
        return\
            f"NN ({self.nn_bits_resid} + {self.nn_bits_warmup}):\n{self.nn_bits_total}\n" \
            f"Stream+LPC ({self.lpc_bits_resid} + {self.lpc_bits_warmup} + {self.lpc_bits_coeff}):\n{self.lpc_bits_total}\n" \
            f"Total difference: {100 * self.nn_bits_total / self.lpc_bits_total:.3f} %"

    def print_latex_pres(self):
        improvement = 100 * self.nn_bits_total / self.lpc_bits_total
        print("\t\t" r"\begin{tabular}{l|ll}")
        print("\t\t\t" r"& Linear & Neural \\")
        print("\t\t\t" f"Residual & {self.lpc_bits_resid} & {self.nn_bits_resid} " r"\\")
        print("\t\t\t" f"Warm-up & {self.lpc_bits_warmup} & {self.nn_bits_warmup} " r"\\")
        print("\t\t\t" f"Coeff & {self.lpc_bits_coeff} & {self.nn_bits_coeff} " r"\\")
        print("\t\t\t" r"\hline")
        print("\t\t\t" f"Total & {self.lpc_bits_total} & {self.nn_bits_total} " r"\\")
        print("\t\t\t" r"$\Delta$ & 100\,\% & " f"{improvement:.2f}" r"\,\% " r"\\")
        print("\t\t" r"\end{tabular}")

    def print_latex_doc(self):
        improvement = 100 * self.nn_bits_total / self.lpc_bits_total
        print("\t" r"\begin{tabular}{l|ll}")
        print("\t\t" r"\toprule")
        print("\t\t" r"& Linear & Neural \\")
        print("\t\t" r"\midrule")
        print("\t\t" f"Residual & {fbl(self.lpc_bits_resid)} & {fbl(self.nn_bits_resid)} " r"\\")
        print("\t\t" f"Warm-up & {fbl(self.lpc_bits_warmup)} & {fbl(self.nn_bits_warmup)} " r"\\")
        print("\t\t" f"Coeff & {fbl(self.lpc_bits_coeff)} & {fbl(self.nn_bits_coeff)} " r"\\")
        print("\t\t" r"\midrule")
        print("\t\t" f"Total & {fbl(self.lpc_bits_total)} & {fbl(self.nn_bits_total)} " r"\\")
        print("\t\t" r"$\Delta$ & 100\,\% & " f"{improvement:.2f}" r"\,\% " r"\\")
        print("\t\t" r"\bottomrule")
        print("\t" r"\end{tabular}")

    def print_latex_doc_comp(self, neural: "Stats"):
        self_improvement = 100 * self.nn_bits_total / self.lpc_bits_total
        neural_improvement = 100 * neural.nn_bits_total / neural.lpc_bits_total
        print("\t" r"\begin{tabular}{l|lll}")
        print("\t\t" r"\toprule")
        print("\t\t" r"& Linear & Neural & Residual Neural \\")
        print("\t\t" r"\midrule")
        print("\t\t" f"Residual & {fbl(self.lpc_bits_resid)} & {fbl(neural.nn_bits_resid)} & {fbl(self.nn_bits_resid)} " r"\\")
        print("\t\t" f"Warm-up & {fbl(self.lpc_bits_warmup)} & {fbl(neural.nn_bits_warmup)} & {fbl(self.nn_bits_warmup)} " r"\\")
        print("\t\t" f"Coeff & {fbl(self.lpc_bits_coeff)} & {fbl(neural.nn_bits_coeff)} & {fbl(self.nn_bits_coeff)} " r"\\")
        print("\t\t" r"\midrule")
        print("\t\t" f"Total & {fbl(self.lpc_bits_total)} & {fbl(neural.nn_bits_total)} & {fbl(self.nn_bits_total)} " r"\\")
        print("\t\t" r"$\Delta$ & 100\,\% & " f"{neural_improvement:.2f}" r"\,\% " f"& {self_improvement:.2f}" r"\,\% " r"\\")
        print("\t\t" r"\bottomrule")
        print("\t" r"\end{tabular}")

def read(file) -> (np.array, int):
    """
    Read a Straw file (compatibility function to soundfile.read)
    :param file: Input file
    :return: soundfile compatible array and samplerate
    """
    d = Decoder()
    d.load_file(Path(file))
    d.decode()
    return d.get_soundfile_compatible_array(), d.get_params().sample_rate


def write(file, data: np.array, samplerate: int):
    """
    Write a Straw file (compatibility function to soundfile.write)
    :param file: Output file
    :param data: Data to be written
    :param samplerate: Sample rate of the given data
    :return: None
    """
    e = Encoder()
    e.load_data(data, samplerate, data.dtype.itemsize * 8)
    e.encode()
    e.save_file(Path(file).open("wb"))


def _encode(args) -> Stats:
    """
    Internal encoder call from the executable script
    :param args: command line args (see straw/__main__.py)
    :return: None
    """
    e = Encoder(flac_mode=False,
                dynamic_blocksize=args.dynamic_blocksize,
                min_block_size=args.min_frame_size,
                max_block_size=args.max_frame_size,
                framing_treshold=args.framing_treshold,
                framing_resolution=args.framing_resolution,
                responsiveness=args.rice_responsiveness,
                parallelize=args.parallel,
                show_progress=False)

    if not args.silent:
        print(f"Loading file ... ", end="", file=sys.stderr)
    start = timeit.default_timer()
    e.load_file(Path(args.input_files[0]))
    stop = timeit.default_timer()
    if not args.silent:
        print(f"DONE in {stop - start:.3f} s", file=sys.stderr)

    if not args.silent:
        print(f"Encoding ... ", end="", file=sys.stderr)
    mid = timeit.default_timer()
    e.encode()

    # Model prediction for frame
    model = NeuralLPCPredictor(order=16)
    model.load_state_dict(torch.load("eval-checkpoints/ami_o16_bs16384.pth")["model_state"])
    # model = NeuralLPCPredictor(order=16)
    # model.load_state_dict(torch.load("checkpoints/adamw_ami_alt2_o16_bs16384_20.pth")["model_state"])
    # model = NeuralLPCPredictor(order=32)
    # model.load_state_dict(torch.load("checkpoints/adamw_ami_alt2_o32_bs16384_20.pth")["model_state"])

    signal = np.concatenate(e.get_data()[e.get_data()["channel"] == 0]["frame"].to_list())
    residuals = [signal[model.order:] - compute_prediction_fast_chunked(model, signal)]

    s = Stats()
    s.nn_bits_resid = len(e._ricer.frame_to_bitstream(residuals[0], 6))
    s.nn_bits_coeff = 0
    s.nn_bits_warmup = model.order * 16
    s.nn_bits_total = s.nn_bits_resid + s.nn_bits_warmup

    s.lpc_bits_resid = e._data[e._data["channel"] == 0]["stream"].apply(len).sum()
    s.lpc_bits_coeff = e._lpc_order * e._lpc_precision * len(e._data[e._data["channel"] == 0])
    s.lpc_bits_warmup = e._lpc_order * 16 * len(e._data[e._data["channel"] == 0])
    s.lpc_bits_total = s.lpc_bits_resid + s.lpc_bits_coeff + s.lpc_bits_warmup

    stop = timeit.default_timer()
    if not args.silent:
        print(f"DONE in {stop - mid:.3f} s", file=sys.stderr)

    if args.verbose and not args.silent:
        e.print_stats(args.output_file, stream=sys.stderr)

    if not args.silent:
        print(f"Total processing time: {stop - start:.3f} s", file=sys.stderr)

    return s

def _encode_res(args) -> Stats:
    """
    Internal encoder call from the executable script
    :param args: command line args (see straw/__main__.py)
    :return: None
    """
    e = Encoder(flac_mode=False,
                dynamic_blocksize=args.dynamic_blocksize,
                min_block_size=args.min_frame_size,
                max_block_size=args.max_frame_size,
                framing_treshold=args.framing_treshold,
                framing_resolution=args.framing_resolution,
                responsiveness=args.rice_responsiveness,
                parallelize=args.parallel,
                show_progress=False)

    if not args.silent:
        print(f"Loading file ... ", end="", file=sys.stderr)
    start = timeit.default_timer()
    e.load_file(Path(args.input_files[0]))
    stop = timeit.default_timer()
    if not args.silent:
        print(f"DONE in {stop - start:.3f} s", file=sys.stderr)

    if not args.silent:
        print(f"Encoding ... ", end="", file=sys.stderr)
    mid = timeit.default_timer()
    e.encode()

    # Model prediction for residual
    model = NeuralLPCPredictor(order=16)
    model.load_state_dict(torch.load("eval-checkpoints/ami_o16_bs16384_resid.pth")["model_state"])
    # model = NeuralLPCPredictor(order=16)
    # model.load_state_dict(torch.load("checkpoints/alt2_residuals_ami_o16_bs16384_20.pth")["model_state"])

    lpc_residuals = np.concatenate([f for f in e.get_data()[e.get_data()["channel"] == 0]["residual"] if f is not None])
    residuals = [lpc_residuals[model.order:] - compute_prediction_fast_chunked(model, lpc_residuals)]

    s = Stats()
    s.nn_bits_resid = len(e._ricer.frame_to_bitstream(residuals[0], 6))
    s.nn_bits_warmup = model.order * 16
    s.nn_bits_total = s.nn_bits_resid + s.nn_bits_warmup

    s.lpc_bits_resid = e._data[e._data["channel"] == 0]["stream"].apply(len).sum()
    s.lpc_bits_coeff = e._lpc_order * e._lpc_precision * len(e._data[e._data["channel"] == 0])
    s.lpc_bits_warmup = e._lpc_order * 16 * len(e._data[e._data["channel"] == 0])
    s.lpc_bits_total = s.lpc_bits_resid + s.lpc_bits_coeff + s.lpc_bits_warmup

    # We also need to store LPC stuff
    s.nn_bits_coeff = s.lpc_bits_coeff
    s.nn_bits_warmup += s.lpc_bits_warmup

    stop = timeit.default_timer()
    if not args.silent:
        print(f"DONE in {stop - mid:.3f} s", file=sys.stderr)

    if args.verbose and not args.silent:
        e.print_stats(args.output_file, stream=sys.stderr)

    if not args.silent:
        print(f"Total processing time: {stop - start:.3f} s", file=sys.stderr)

    return s

def _make_residuals(file: Path):
    """
    Internal encoder call from the executable script
    :param args: command line args (see straw/__main__.py)
    :return: None
    """
    global gargs
    args = gargs

    e = Encoder(flac_mode=False,
                dynamic_blocksize=args.dynamic_blocksize,
                min_block_size=args.min_frame_size,
                max_block_size=args.max_frame_size,
                framing_treshold=args.framing_treshold,
                framing_resolution=args.framing_resolution,
                responsiveness=args.rice_responsiveness,
                parallelize=False,
                show_progress=False)

    target_file = Path(args.make_residuals) / file.name
    if not args.silent:
        print(f"Converting file {file} -> {target_file}", file=sys.stderr)
    e.load_file(file)

    e.encode()
    sf.write(target_file, e.residual_contiguous, e.sample_rate)
    # e.residual.to_pickle(target_file)

gargs = None


def run(args):
    """
    Run the encoder/decoder
    :param args: command line args (see straw/__main__.py)
    :return: None
    """
    if args.verbose and not args.silent:
        print(args, file=sys.stderr)

    if args.make_residuals:
        files = []
        files.extend(Path(args.input_files[0]).expanduser().rglob("*.flac"))
        files.extend(Path(args.input_files[0]).expanduser().rglob("*.wav"))
        Path(args.make_residuals).mkdir(exist_ok=True)
        global gargs
        gargs = args
        with Pool(cpu_count()) as pool:
            pool.map(_make_residuals, files)
        return

    if not args.decode:
        s = _encode(args)
        _encode_res(args).print_latex_doc_comp(s)
    else:
        raise NotImplementedError("Decoding is not supported")
