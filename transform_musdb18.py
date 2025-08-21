import subprocess
import sys
from pathlib import Path


def process_file(file: Path, stream_n: int):
    root_path = file.parent.with_suffix(f".{stream_n}")
    root_path.mkdir(exist_ok=True)

    target_file = (root_path / file.name).with_suffix(".flac")

    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error",
           "-i", file,
           "-map", f"0:{stream_n}",
           "-sample_fmt", "s16",
           "-ar", "16000",
           "-y",
           target_file]

    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        print(f"Command failed for {file}: {e}", file=sys.stderr)

    print(f"Successfully processed '{target_file}'")


def run_command_on_files(files):
    if not files:
        return

    for file in files:
        # 0 - The mixture
        process_file(file, 0)
        # 4 - The vocals
        process_file(file, 4)

if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise RuntimeError("Please supply the directory pointing to the dataset")

    db_path = Path(sys.argv[1]).expanduser()
    if not db_path.exists():
        raise RuntimeError(f"The directory '{db_path}' does not exist")

    run_command_on_files(db_path.rglob("*.mp4"))
