import timeit

import numpy as np
import pandas as pd
import seaborn as sns
import torch

from figures.base import BasePlot
from straw.lpc import steps
from straw.npc.model import NeuralLPCPredictor
from straw.npc.predict import compute_residuals_fast, compute_prediction_fast_chunked


class NNPlot(BasePlot):
    miniplots_height = 2
    miniplots_aspect = 4
    iscale = 2 ** 15

    def __init__(self, e, args, model_order: int, model_path: str):
        super().__init__(e, args)

        self.model = NeuralLPCPredictor(order=model_order)
        self.model.load_state_dict(torch.load(model_path)["model_state"])

    def sample_frame(self, seq=0):
        frame = self._e.sample_frame(seq)["frame"]
        frame = torch.from_numpy(frame.astype(np.float32)) / self.iscale
        return frame

    def noise_frame(self):
        samples = len(self._e.sample_frame()["frame"])
        np.random.seed(0)
        signal = np.random.normal(0, 1, samples)
        return torch.from_numpy(signal.astype(np.float32))

    def prediction_comparison(self, filename):
        frame = self._e.sample_frame()["frame"]

        predictions = compute_prediction_fast_chunked(self.model, frame)
        residuals = frame[self.model.order:] - predictions

        shift = 63
        samples = 160
        shift += self._e.order

        df = pd.DataFrame({
            "sample": [i for i in range(samples)] +
                      [i for i in range(samples)] +
                      [i for i in range(samples)] +
                      [i for i in range(samples)],
            "Signal": ["Original" for _ in range(samples)] +
                      ["Predicted" for _ in range(samples)] +
                      ["Residual" for _ in range(samples)] +
                      ["Residual" for _ in range(samples)],
            "value": np.concatenate([frame[shift + self.model.order:shift + self.model.order + samples],
                                     predictions[shift:shift + samples],
                                     residuals[shift:shift + samples],
                                     residuals[shift:shift + samples]]),
            "type": ["Frame" for _ in range(samples * 3)] + ["Residual (scaled)" for _ in range(samples)]
        })

        s = sns.relplot(data=df, kind="line", col="type", col_wrap=1, hue="Signal", x="sample", y="value",
                        height=2.5, aspect=3, facet_kws={"sharey": False, "sharex": False})

        s.set_titles("{col_name}")
        s.set_xlabels("Sample")
        s.set_ylabels("Sample value (16-bit)")
        s.tight_layout()

        self.save(filename)

    def residual_hist(self, filename):
        # Idea: compare hist of speech and non-speech frame
        seq = 80 if "music" in self._args.fig_pref else 0
        frame = self.sample_frame(seq)

        residuals, _ = compute_residuals_fast(self.model, frame, return_preds=True)
        residuals *= self.iscale

        enc_frame = self._e.sample_frame(seq)
        f = enc_frame["frame"][enc_frame["qlp"].shape[0]:]
        pred = steps.predict_signal(enc_frame["frame"], enc_frame["qlp"], enc_frame["shift"])
        lpc_residuals = f - pred
        rs = min(len(residuals), len(lpc_residuals))

        df = pd.DataFrame({
            "sample": [i for i in range(rs)] * 2,
            "Predictor": ["Linear" for _ in range(rs)] +
                         ["Neural" for _ in range(rs)],
            "Value": np.concatenate([lpc_residuals[:rs], residuals[:rs]]),
        })

        s = sns.displot(data=df, x="Value", col="Predictor", col_wrap=1, kde=True,
                        height=2.5, aspect=3, facet_kws={"sharey": True, "sharex": False})

        s.set_titles("Predictor = {col_name}")
        s.set_xlabels("Residual value (16-bit)")
        s.set_ylabels("Count")
        s.tight_layout()

        self.save(filename)

    def residual_hist_full(self, filename, pred_type="frame"):
        data = self._e.get_data()
        signal = np.concatenate(data[data["channel"] == 0][pred_type].to_list())
        lpc_residuals = np.concatenate(data[data["channel"] == 0]["residual"].to_list())

        # residuals = np.load("residuals.npy")

        residuals = signal[self.model.order:] - compute_prediction_fast_chunked(self.model, signal)
        np.save("residuals.npy", residuals)

        rs = min(len(residuals), len(lpc_residuals))

        df = pd.DataFrame({
            "sample": [i for i in range(rs)] * 2,
            "Predictor": ["Linear" for _ in range(rs)] +
                         ["Neural" for _ in range(rs)],
            "Value": np.concatenate([lpc_residuals[:rs], residuals[:rs]]),
        })

        s = sns.displot(data=df, x="Value", col="Predictor", col_wrap=1, kde=False,
                        bins=4000,
                        height=2.5, aspect=3, facet_kws={"sharey": True, "sharex": False})

        s.set_titles("Predictor = {col_name}")
        s.set_xlabels("Residual value (16-bit)")
        s.set_ylabels("Count")
        s.tight_layout()
        s.set(xlim=(-80, 80))

        self.save(filename)

    def reprediction_comparison(self, filename):
        enc_frame = self._e.sample_frame(0)
        f = enc_frame["frame"][enc_frame["qlp"].shape[0]:]
        pred = steps.predict_signal(enc_frame["frame"], enc_frame["qlp"], enc_frame["shift"])
        lpc_residuals = f - pred
        lpc_residuals = torch.from_numpy(lpc_residuals.astype(np.float32)) / self.iscale

        residuals, predictions = compute_residuals_fast(self.model, lpc_residuals, return_preds=True)
        lpc_residuals = lpc_residuals[self.model.order:] * self.iscale
        predictions *= self.iscale
        residuals *= self.iscale

        df = pd.DataFrame({
            "sample": [i for i in range(len(residuals))] * 2,
            "Residual": ["Original residual after LPC" for _ in residuals] +
                        ["Recursive residual" for _ in residuals],
            "Value": np.concatenate([lpc_residuals, residuals]),
        })

        s = sns.displot(data=df, x="Value", col="Residual", col_wrap=1, kde=True,
                        height=2.5, aspect=3, facet_kws={"sharey": True, "sharex": False})

        s.set_titles("{col_name}")
        s.set_xlabels("Residual value (16-bit)")
        s.set_ylabels("Count")
        s.tight_layout()

        self.save(filename)

    def complexity_layers(self, filename,
                          layers=(4, 5, 6, 7, 8, 9, 10, 11),
                          repeat=1):
        frame = self._e.sample_frame()["frame"]
        df_dict = {
            "type": [],
            "value": [],
            "Number of TCNBlocks": [],
        }

        for n_layers in layers:
            model = NeuralLPCPredictor(order=8, num_layers=n_layers)
            for _ in range(repeat):
                start = timeit.default_timer()
                compute_prediction_fast_chunked(model, frame)
                stop = timeit.default_timer()
                df_dict["type"].append("Inference Time")
                df_dict["value"].append(stop - start + repeat)
                df_dict["Number of TCNBlocks"].append(n_layers)
                df_dict["type"].append("Model Parameters")
                df_dict["value"].append(model.count_parameters())
                df_dict["Number of TCNBlocks"].append(n_layers)

        df = pd.DataFrame(df_dict)

        s = sns.relplot(data=df, kind="line", col="type", col_wrap=1,
                        x="Number of TCNBlocks", y="value", facet_kws={"sharey": False, "sharex": False},
                        height=self.miniplots_height, aspect=self.miniplots_aspect)

        s.set_titles("{col_name}")
        s.set_xlabels("Number of TCNBlocks")
        s.axes.flatten()[0].set_ylabel("Average Time [s]")
        s.axes.flatten()[1].set_ylabel("Parameters")
        s.tight_layout()

        self.save(filename)

    def complexity_channels(self, filename,
                            channels=(4, 8, 16, 32, 64, 128, 256),
                            repeat=1):
        frame = self._e.sample_frame()["frame"]
        df_dict = {
            "type": [],
            "value": [],
            "Number of Channels": [],
        }

        for n_channels in channels:
            model = NeuralLPCPredictor(channels=n_channels)
            for _ in range(repeat):
                start = timeit.default_timer()
                compute_prediction_fast_chunked(model, frame)
                stop = timeit.default_timer()
                df_dict["type"].append("Inference Time")
                df_dict["value"].append(stop - start)
                df_dict["Number of Channels"].append(n_channels)
                df_dict["type"].append("Model Parameters")
                df_dict["value"].append(model.count_parameters())
                df_dict["Number of Channels"].append(n_channels)

        df = pd.DataFrame(df_dict)

        s = sns.relplot(data=df, kind="line", col="type", col_wrap=1,
                        x="Number of Channels", y="value", facet_kws={"sharey": False, "sharex": False},
                        height=self.miniplots_height, aspect=self.miniplots_aspect)

        s.set_titles("{col_name}")
        s.set_xlabels("Number of Channels")
        s.axes.flatten()[0].set_ylabel("Average Time [s]")
        s.axes.flatten()[1].set_ylabel("Parameters")
        s.tight_layout()

        self.save(filename)

    def complexity_order(self, filename,
                            orders=(4, 8, 16, 32, 64, 128, 256),
                            repeat=1, residual=False):
        frame = self._e.sample_frame()["frame"]
        df_dict = {
            "type": [],
            "value": [],
            "Order": [],
        }

        for _ in range(repeat):
            for order in orders:
                model = NeuralLPCPredictor(order=order if not residual else 24, num_layers=3)
                start = timeit.default_timer()
                if residual:
                    lpc = steps.compute_lpc(frame, order)
                    qlp, precision, shift = steps.quantize_lpc_cython(lpc, self._e._lpc_precision)
                    pred = steps.predict_signal(frame, qlp, shift)
                    lpc_residuals = frame[order:] - pred
                    compute_prediction_fast_chunked(model, lpc_residuals)
                else:
                    compute_prediction_fast_chunked(model, frame)
                stop = timeit.default_timer()
                df_dict["type"].append("Inference Time")
                df_dict["value"].append(stop - start)
                df_dict["Order"].append(order)
                df_dict["type"].append("Model Parameters")
                df_dict["value"].append(model.count_parameters())
                df_dict["Order"].append(order)

        df = pd.DataFrame(df_dict)

        s = sns.relplot(data=df, kind="line", col="type", col_wrap=1,
                        x="Order", y="value", facet_kws={"sharey": False, "sharex": False},
                        height=self.miniplots_height, aspect=self.miniplots_aspect)

        s.set_titles("{col_name}")
        s.set_xlabels("Order")
        s.axes.flatten()[0].set_ylabel("Average Time [s]")
        s.axes.flatten()[1].set_ylabel("Parameters")
        s.tight_layout()

        self.save(filename)
