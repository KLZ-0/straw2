import argparse
import os
from pathlib import Path

import torch

from progress import ProgressBar

torch.backends.cudnn.benchmark = True
import torchaudio
import soundfile as sf
from torch.utils.data import IterableDataset, DataLoader
from model import NeuralLPCPredictor


def parse_args():
    parser = argparse.ArgumentParser(description="Train Neural LPC Predictor")
    parser.add_argument("--audio_dir", type=str, required=True,
                        help="Path to directory containing .wav or .flac files for training")
    parser.add_argument("--order", type=int, default=16,
                        help="Prediction order (number of past samples)")
    parser.add_argument("--batch_size", type=int, default=8192,
                        help="Batch size for training")
    parser.add_argument("--lr", type=float, default=1e-3,
                        help="Learning rate")
    parser.add_argument("--epochs", type=int, default=10,
                        help="Number of training epochs")
    parser.add_argument("--accum_steps", type=int, default=4,
                        help="Number of mini-batches to accumulate before stepping")
    parser.add_argument("--steps_per_epoch", type=int, default=None,
                        help="Number of batches per epoch; overrides full dataset traversal")
    parser.add_argument("--save_path", type=str, default="checkpoints/checkpoint.pth",
                        help="Where to save model checkpoints")
    parser.add_argument("--load_checkpoint", type=str, default=None,
                        help="Load a specific checkpoint to resume training")
    parser.add_argument("--device", type=str,
                        default="cuda" if torch.cuda.is_available() else "cpu",
                        help="Device to train on")
    return parser.parse_args()


class AudioFolderIterable(IterableDataset):
    def __init__(self, audio_dir, order):
        self.order = order
        exts = ("*.wav", "*.flac")
        self.paths = []
        for ext in exts:
            self.paths.extend(Path(audio_dir).expanduser().rglob(ext))
        assert self.paths, f"No audio files found in {audio_dir}"

    def __iter__(self):
        worker_info = torch.utils.data.get_worker_info()
        paths = self.paths if worker_info is None else self.paths[worker_info.id::worker_info.num_workers]
        for path in paths:
            wav, sr = torchaudio.load(str(path))
            if wav.size(0) > 1:
                wav = wav.mean(dim=0, keepdim=True)
            wav = wav.squeeze(0).clamp(-1.0, 1.0)
            length = wav.size(0)
            num_windows = max(0, length - self.order)
            if num_windows <= 0:
                continue
            indices = torch.randperm(num_windows)
            for idx in indices.tolist():
                i = idx + self.order
                x = wav[i-self.order:i]
                y = wav[i]
                yield x.unsqueeze(0), y


def collate_fn(batch):
    xs, ys = zip(*batch)
    x_batch = torch.stack(xs, dim=0)
    y_batch = torch.stack([y.unsqueeze(0) for y in ys], dim=0).squeeze(1)
    return x_batch, y_batch


def train():
    args = parse_args()
    device = torch.device(args.device)
    print(f"Using device: {device}")

    print("Setting up data stream...")
    dataset = AudioFolderIterable(args.audio_dir, args.order)

    if args.steps_per_epoch:
        steps = args.steps_per_epoch
        print(f"Fixed steps_per_epoch: {steps} batches per epoch")
    else:
        total_windows = 0
        for path in dataset.paths:
            info = sf.info(str(path))
            total_windows += max(0, info.frames - args.order)
        steps = (total_windows + args.batch_size - 1) // args.batch_size
        print(f"Estimated windows: {total_windows}, batches per epoch: {steps}")

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=os.cpu_count(),
        pin_memory=True,
        persistent_workers=True,
        collate_fn=collate_fn
    )

    model = NeuralLPCPredictor(order=args.order).to(device)
    if args.load_checkpoint is not None:
        model.load_state_dict(torch.load(args.load_checkpoint)["model_state"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    criterion = torch.nn.MSELoss()
    accum_steps = args.accum_steps
    best_loss = float("inf")

    with ProgressBar(plot_history=True, show_plot=False, plot_title=f"Training", plot_path="generated") as progress:
        progress.header(args.epochs)
        for epoch in range(1, args.epochs + 1):
            progress.epoch_start(number=epoch, size=steps)

            model.train()
            optimizer.zero_grad()
            total_loss = 0.0
            print(f"Epoch {epoch}/{args.epochs} start")

            for batch_idx, (x, y) in enumerate(loader, 1):
                if batch_idx > steps:
                    break
                x, y = x.to(device), y.to(device)
                preds = model(x.squeeze(1))
                loss = criterion(preds, y) / accum_steps
                loss.backward()

                if batch_idx % accum_steps == 0:
                    optimizer.step()
                    optimizer.zero_grad()

                total_loss += loss.item() * accum_steps
                progress.epoch_advance()

            if batch_idx % accum_steps != 0:
                optimizer.step()
                optimizer.zero_grad()

            epoch_loss = total_loss / batch_idx
            save_file = Path(args.save_path)
            save_file.parent.mkdir(exist_ok=True)
            save_file = save_file.with_stem(save_file.stem + f"_{epoch}")
            print(f"Epoch {epoch} complete. MSE: {epoch_loss:.6f}")
            if epoch_loss < best_loss:
                best_loss = epoch_loss
                torch.save({
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "optim_state": optimizer.state_dict(),
                    "loss": epoch_loss
                }, save_file)
                print(f"Improved loss, checkpoint saved to {save_file}")
            else:
                print(f"No improvement (best: {best_loss:.6f}), skipping save.")
            progress.epoch_end(accuracy=0, loss=epoch_loss)


if __name__ == "__main__":
    train()
