import argparse
import lzma
import os
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import seaborn as sns
import soundfile as sf


class Files:
    def __init__(self, input_file: Path, args: argparse.Namespace):
        self.input = input_file
        self.lossy = input_file.with_suffix(args.ext)
        self.flac = input_file.with_suffix(".flac")
        self.decoded = input_file.with_suffix(".decoded.wav")
        self.residual = input_file.with_suffix(".res.xz")

    @staticmethod
    def to_size(f: Path):
        return f.stat().st_size / 2 ** 10

    def print_stats(self, latex=False):
        if not self.input.exists():
            print(f"File {self.input} does not exist, cannot print stats.")
            return

        orig_bytes = self.to_size(self.input)
        flac_bytes = self.to_size(self.flac)
        lossy_bytes = self.to_size(self.lossy)
        res_bytes = self.to_size(self.residual)
        improvement = 100 * (lossy_bytes + res_bytes) / flac_bytes
        name = self.input.stem.replace("_", r"\_")
        if latex:
            print(f"\t\t{name} & {orig_bytes:.2f}" r"\,kiB & ", end="")
            print(f"{flac_bytes:.2f}" r"\,kiB & ", end="")
            print(f"{lossy_bytes + res_bytes:.2f}" r"\,kiB & ", end="")
            print(f"{improvement:.2f}" r"\,\% ", end="")
            print(r"\\")
        else:
            print(f"Original size: {orig_bytes:.2f} kiB")
            print(f"FLAC size: {flac_bytes:.2f} kiB")
            print(f"Compressed size: {lossy_bytes + res_bytes:.2f} kiB")
            print(f"From: {lossy_bytes:.2f} + {res_bytes:.2f} kiB")
            print(f"Improvement: {improvement:.2f} %")


def encode_with_ffmpeg(input_path: Path, output_path: Path, codec: str = "mp3"):
    subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", input_path, "-acodec", codec, "-b:a", "48K", output_path
    ], check=True)


def decode_with_ffmpeg(input_path: Path, output_path: Path):
    subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", input_path, "-b:a", "48K", output_path
    ], check=True)


def encode_with_encodec(input_path: Path, output_path: Path):
    subprocess.run([
        "encodec", "-f", input_path, output_path
    ], check=True)


def decode_with_encodec(input_path: Path, output_path: Path):
    subprocess.run([
        "encodec", "-f", input_path, output_path
    ], check=True)


def compute_residual(original_path: Path, decoded_path: Path, plot: bool = False) -> np.ndarray:
    orig, sr1 = sf.read(original_path, dtype="int16")
    decoded, sr2 = sf.read(decoded_path, dtype="int16")
    assert sr1 == sr2, "Sample rates don't match"
    residual = orig - decoded

    if plot:
        from matplotlib import pyplot as plt
        shift = 95
        samples = 160

        df = pd.DataFrame({
            "sample": [i for i in range(samples)] +
                      [i for i in range(samples)] +
                      [i for i in range(samples)] +
                      [i for i in range(samples)],
            "Signal": ["Original" for _ in range(samples)] +
                      ["Decoded" for _ in range(samples)] +
                      ["Residual" for _ in range(samples)] +
                      ["Residual" for _ in range(samples)],
            "value": np.concatenate([orig[shift:shift + samples],
                                     decoded[shift:shift + samples],
                                     residual[shift:shift + samples],
                                     residual[shift:shift + samples]]),
            "type": ["Frame" for _ in range(samples * 3)] + ["Residual (scaled)" for _ in range(samples)]
        })

        s = sns.relplot(data=df, kind="line", col="type", col_wrap=1, hue="Signal", x="sample", y="value", height=2.5,
                        aspect=3, facet_kws={"sharey": False, "sharex": False})

        s.set_titles("{col_name}")
        s.set_xlabels("Sample")
        s.set_ylabels("Sample value (16-bit)")
        s.tight_layout()

        fig_dir = Path("figures")
        fig_dir.mkdir(exist_ok=True)
        plt.savefig(fig_dir / "mp3_residual_comparison.pdf")
        plt.show()

    return residual.astype(np.int16)


def encode_residual_lzma(residual: np.ndarray, out_path: Path):
    raw_bytes = residual.tobytes()
    compressed = lzma.compress(raw_bytes)
    with open(out_path, "wb") as f:
        f.write(compressed)


def encode_audio_with_residual(args: argparse.Namespace, verbose=False) -> list[Files]:
    fs = [Files(i, args) for i in args.input_files]

    for f in fs:
        if f.input.suffix != ".wav":
            print(f"File {f.input} is not .wav, skipping...")
            continue

        if not f.input.exists():
            print(f"File {f.input} does not exist, skipping...")
            continue

        encode_with_ffmpeg(f.input, f.flac, "flac")
        if args.codec == "ecdc":
            encode_with_encodec(f.input, f.lossy)
            decode_with_encodec(f.lossy, f.decoded)
        else:
            encode_with_ffmpeg(f.input, f.lossy, args.codec)
            decode_with_ffmpeg(f.lossy, f.decoded)
        residual = compute_residual(f.input, f.decoded, plot=True)
        encode_residual_lzma(residual, f.residual)

        os.remove(f.decoded)
        if verbose:
            print(f"===\nDone: '{f.lossy}', '{f.residual}'")
            f.print_stats(latex=False)

    return fs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Lossless audio codec wrapper encoder")
    parser.add_argument("-i", "--input", dest="input_files", metavar="INPUT_FILE", type=Path, nargs="+",
                        help="Input files for encoding", required=True)
    parser.add_argument("--lossy-codec", dest="codec", type=str, default="mp3",
                        help="Lossy codec to use for encoding (default: 'mp3', use 'ecdc' for Encodec)")
    parser.add_argument("--lossy-extension", dest="ext", type=str, default=".mp3",
                        help="Lossy extension to use for encoding (default: '.mp3')")

    files = encode_audio_with_residual(parser.parse_args(), verbose=True)
    print("=== Latex table ===")
    for f in files:
        f.print_stats(latex=True)
