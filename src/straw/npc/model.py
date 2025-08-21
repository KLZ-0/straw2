import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import weight_norm


class BaseModel(nn.Module):
    def count_parameters(self, print_table=False):
        from prettytable import PrettyTable
        table = PrettyTable(["Modules", "Parameters"])
        total_params = 0
        for name, parameter in self.named_parameters():
            if not parameter.requires_grad:
                continue
            params = parameter.numel()
            table.add_row([name, params])
            total_params += params

        if print_table:
            print(table)
            print(f"Total Trainable Params: {total_params}")

        return total_params


class CausalConv1d(BaseModel):
    """
    A 1D convolution with causal padding.
    """
    def __init__(self, in_channels, out_channels, kernel_size, dilation=1):
        super().__init__()
        self.kernel_size = kernel_size
        self.dilation = dilation
        # No built-in padding: we pad manually in forward
        self.conv = weight_norm(nn.Conv1d(in_channels, out_channels, kernel_size, dilation=dilation, padding=0))

    def forward(self, x):
        # x: (batch, channels, seq_len)
        padding = (self.kernel_size - 1) * self.dilation
        x = F.pad(x, (padding, 0))
        return self.conv(x)


class TCNBlock(BaseModel):
    """
    A single residual block: causal conv + activation + optional residual.
    """
    def __init__(self, in_ch, out_ch, kernel_size, dilation):
        super().__init__()
        self.conv1 = CausalConv1d(in_ch, out_ch, kernel_size, dilation)
        self.conv2 = CausalConv1d(in_ch, out_ch, kernel_size, dilation)
        self.dropout1 = nn.Dropout(0.1)
        self.dropout2 = nn.Dropout(0.1)
        self.relu = nn.ReLU()
        # If channels differ, project residual
        self.downsample = None
        if in_ch != out_ch:
            self.downsample = nn.Conv1d(in_ch, out_ch, kernel_size=1)

    def forward(self, x):
        res = x
        out = self.conv1(x)
        out = self.relu(out)
        out = self.dropout1(out)
        out = self.conv2(out)
        out = self.relu(out)
        out = self.dropout2(out)
        if self.downsample is not None:
            res = self.downsample(res)
        return out + res


class NeuralLPCPredictor(BaseModel):
    def __init__(self, order=16, channels=64, kernel_size=3, num_layers=5):
        super().__init__()
        self.order = order
        # Project 1-channel input to `channels`
        self.input_conv = CausalConv1d(1, channels, kernel_size=1)
        # Build TCN layers with exponentially increasing dilation
        layers = []
        for i in range(num_layers):
            dilation = 2 ** i
            layers.append(TCNBlock(channels, channels, kernel_size, dilation))
        self.tcn = nn.Sequential(*layers)
        # Project back to 1-channel output
        self.output_conv = CausalConv1d(channels, 1, kernel_size=1)

    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(1)
        assert x.size(2) == self.order, f"Expected sequence length {self.order}, got {x.size(2)}"

        out = self.input_conv(x)
        out = self.tcn(out)
        out = self.output_conv(out)
        # Take the last time-step output
        return out[..., -1].squeeze(1)


if __name__ == "__main__":
    batch_size = 3
    from torchview import draw_graph

    order = 16
    model_graph = draw_graph(NeuralLPCPredictor(order=order),
                             input_size=(batch_size, order),
                             expand_nested=True,
                             graph_dir="TB",
                             show_shapes=True,
                             depth=3)

    model_graph.visual_graph.attr("graph", margin="0", pad="0")
    model_graph.visual_graph.render("NeuralLPCPredictor", format="pdf")

    channels = 64
    kernel_size = 3
    dilation = 2
    model_graph = draw_graph(TCNBlock(channels, channels, kernel_size, dilation),
                             input_size=(batch_size, channels, order),
                             expand_nested=True,
                             graph_dir="TB",
                             show_shapes=False,
                             depth=2)

    model_graph.visual_graph.attr("graph", margin="0", pad="0")
    model_graph.visual_graph.render("TCNBlock", format="pdf")

    model_graph = draw_graph(CausalConv1d(channels, channels, kernel_size, dilation),
                             input_size=(batch_size, channels, order),
                             expand_nested=True,
                             graph_dir="TB",
                             show_shapes=False,
                             depth=2)

    model_graph.visual_graph.attr("graph", margin="0", pad="0")
    model_graph.visual_graph.render("CausalConv1d", format="pdf")

    NeuralLPCPredictor(order=order).count_parameters(print_table=True)
    TCNBlock(channels, channels, kernel_size, dilation).count_parameters(print_table=True)
    CausalConv1d(channels, channels, kernel_size, dilation).count_parameters(print_table=True)
