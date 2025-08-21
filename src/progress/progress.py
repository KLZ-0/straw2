from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from rich.progress import Progress, SpinnerColumn, TimeElapsedColumn, TextColumn, MofNCompleteColumn, \
    TimeRemainingColumn


class History:
    accuracy = []
    loss = []
    size = 0
    plot_path: Path

    def __init__(self, plot_path: Path):
        self.plot_path = plot_path
        self.plot_path.mkdir(exist_ok=True, parents=True)

    def add(self, accuracy: float, loss: float):
        self.accuracy.append(accuracy)
        self.loss.append(loss)
        self.size += 1

    def plot(self, show, title=""):
        if self.size == 0:
            return
        peak_acc = max(self.accuracy)
        timestamp = datetime.now().strftime("%H-%M-%S")

        plt.style.use("ggplot")
        fig, ax1 = plt.subplots()
        fig.tight_layout(rect=[.05, .05, 0.9, 0.9])
        fig.suptitle(f"{title}, peak accuracy={peak_acc:.2f}%", weight="bold", fontsize="large")

        np.save(self.plot_path / f"{timestamp}.npy", np.array(self.loss))

        ax1.plot(np.array(self.accuracy), color="tab:green")
        ax2 = ax1.twinx()
        ax2.plot(np.array(self.loss), label="Loss", color="tab:blue")

        ax2.grid(None)
        ax1.set_xlabel("Epochs")
        ax1.set_ylabel("Accuracy", color="tab:green")
        ax2.set_ylabel("Loss", color="tab:blue")
        ax1.tick_params(axis="y", labelcolor="tab:green")
        ax2.tick_params(axis="y", labelcolor="tab:blue")
        plt.savefig(self.plot_path / f"{timestamp}.png")
        if show:
            plt.show()


class ProgressBar(Progress):
    last_tasks: deque
    max_bars: int
    header_task = None
    current_task = None
    history: History
    plot_history: bool
    show_plot: bool
    plot_title: str

    def __init__(self, plot_history=False, show_plot=False, max_bars: int = 20, plot_title="", plot_path="figures"):
        super(ProgressBar, self).__init__(
            SpinnerColumn(),
            *Progress.get_default_columns()[:-1],
            TimeElapsedColumn(),
            MofNCompleteColumn(),
            TimeRemainingColumn(),
            TextColumn("{task.fields[acc]}"),
            TextColumn("{task.fields[loss]}")
        )
        self.plot_history = plot_history
        self.show_plot = show_plot
        self.last_tasks = deque(maxlen=max_bars)
        self.max_bars = max_bars
        self.plot_title = plot_title

        if isinstance(plot_path, str):
            plot_path = Path(plot_path)
        self.history = History(plot_path)

    def header(self, epochs):
        self.header_task = self.add_task("Total", total=epochs, acc="Accuracy", loss="Loss")

    def epoch_start(self, number, size):
        if len(self.last_tasks) >= self.max_bars:
            self.update(self.last_tasks[0], visible=False)
        self.current_task = self.add_task(f"Epoch {number}", total=size, acc="", loss="")
        self.last_tasks.append(self.current_task)

    def epoch_advance(self):
        self.update(self.current_task, advance=1)

    def epoch_end(self, accuracy, loss):
        self.update(self.current_task, acc=f"{accuracy:.3f}%", loss=f"{loss:.8f}")
        self.update(self.header_task, advance=1)
        if self.plot_history:
            self.history.add(accuracy, loss)

    def __del__(self):
        if self.plot_history:
            self.history.plot(self.show_plot, title=self.plot_title)
