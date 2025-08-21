import argparse
import lzma
import os
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf


def compare_audio(file1: Path, file2: Path) -> bool:
    audio1, sr1 = sf.read(file1, dtype='int16')
    audio2, sr2 = sf.read(file2, dtype='int16')

    if sr1 != sr2:
        print("Sample rates differ:", sr1, sr2)
        return False

    if audio1.shape != audio2.shape:
        print("Shapes differ:", audio1.shape, audio2.shape)
        return False

    if (audio1 - audio2).any():
        diff = np.abs(audio1 - audio2)
        max_diff = np.max(diff)
        print(audio1[:10])
        print(audio2[:10])
        print(f"Files differ, max difference: {max_diff}")
        return False

    print("Files are identical")
    return True


def decode_with_ffmpeg(input_path: Path, output_path: Path):
    subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", input_path, output_path
    ], check=True)

def decode_with_encodec(input_path: Path, output_path: Path):
    subprocess.run([
        "encodec", "-f", input_path, output_path
    ], check=True)


def decode_residual_lzma(residual_path: Path, shape: tuple) -> np.ndarray:
    with open(residual_path, "rb") as f:
        compressed = f.read()
    raw_bytes = lzma.decompress(compressed)
    residual = np.frombuffer(raw_bytes, dtype=np.int16)
    return residual[:np.prod(shape)].reshape(shape)


def restore_audio(args: argparse.Namespace):
    for in_file in args.input_files:
        if not in_file.exists():
            print(f"File {in_file} does not exist, skipping...")
            continue

        original_path = in_file.with_suffix(".wav")
        residual_path = in_file.with_suffix(".res.xz")
        lossy_decoded_file = in_file.with_suffix(".tmp.wav")
        out_file = in_file.with_suffix(".decoded.wav")
        if in_file.suffix == ".ecdc":
            decode_with_encodec(in_file, lossy_decoded_file)
        else:
            decode_with_ffmpeg(in_file, lossy_decoded_file)

        decoded_audio, sr = sf.read(lossy_decoded_file, dtype="int16")
        if decoded_audio.ndim == 1:
            decoded_audio = decoded_audio.reshape(-1, 1)

        residual = decode_residual_lzma(residual_path, decoded_audio.shape)
        restored = decoded_audio[:len(residual)] + residual
        restored = np.clip(restored, -32768, 32767).astype(np.int16)

        sf.write(out_file, restored, sr, subtype="PCM_16")
        os.remove(lossy_decoded_file)

        print(f"=== {in_file.name} ===\nRestored audio saved to {out_file}")
        compare_audio(original_path, out_file)


# Example usage:
# restore_audio("example.mp3", "example.res.xz")
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Lossless audio codec wrapper decoder")
    parser.add_argument("-i", "--input", dest="input_files", metavar="INPUT_FILE", type=Path, nargs="+",
                        help="Input files for decoding (it is assumed that every file to be decoded has a corresponding residual file)", required=True)

    restore_audio(parser.parse_args())
