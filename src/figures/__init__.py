import sys
from pathlib import Path

from .blocking import FrameBlockingPlot
from .nn import NNPlot
from .static import show_frame


def plot_all(args=None):
    from straw import Encoder
    from .corrections import CorrectionsPlot
    from .experiments import Experiments
    from .lpc import LPCPlot
    from .rice import RicePlot

    print("Welcome to the figure generator!", file=sys.stderr)
    print(f"To disable/enable specific figure generation, comment/uncomment the corresponding line in '{__file__}'",
          file=sys.stderr)

    ###########
    # Special #
    ###########

    e = Encoder(dynamic_blocksize=True)
    # FrameBlockingPlot(e, args).print_sizes()
    # FrameBlockingPlot(e, args).plot_tresholds("blocking_dynamic_tresholds.pdf")
    # RicePlot(e, args).plot_responsiveness("rice_responsiveness.pdf")

    #######################
    # Without corrections #
    #######################

    # e = Encoder(do_corrections=())
    # e.load_file(Path(args.input_files[0]))
    # e.encode()

    # CorrectionsPlot(e, args).shift("shift.pdf")
    # CorrectionsPlot(e, args).gain("gain.pdf")
    # CorrectionsPlot(e, args).offset("offset.pdf")
    # CorrectionsPlot(e, args).all("all.pdf")
    # CorrectionsPlot(e, args).real("corrected_before.pdf")
    # CorrectionsPlot(e, args).real("corrected_shift.pdf", corrected=("shift",))
    # CorrectionsPlot(e, args).real("corrected_gain.pdf", corrected=("gain",))
    # CorrectionsPlot(e, args).real("corrected_bias.pdf", corrected=("bias",))
    # CorrectionsPlot(e, args).real("corrected_all.pdf", corrected=("gain", "shift", "bias"))
    # LPCPlot(e, args).lpc_unit_circle("lpc_unit_circle.pdf")

    ####################
    # With corrections #
    ####################

    # e = Encoder()
    # e.load_file(Path(args.input_files[0]))
    # e.encode()

    # LPCPlot(e, args).print_lpc_and_qlp()
    # LPCPlot(e, args).prediction_comparison("prediction_comparison.pdf")
    # LPCPlot(e, args).residual("residual.pdf")
    # LPCPlot(e, args).common_lpc_autoc_averaging("lpc_averaged.png")
    # LPCPlot(e, args).common_lpc_variances("lpc_averaged_variances.png")
    # RicePlot(e, args).interleave("rice_interleave.pdf")
    # RicePlot(e, args).static_m("rice_static_m.pdf")
    # RicePlot(e, args).dynamic_m("rice_dynamic_m.pdf")
    # RicePlot(e, args).k_diff("rice_k_diff.pdf")
    # RicePlot(e, args).rand_comparison("rice_rand_comparison.pdf")
    # FrameBlockingPlot(e, args).frame_limits("blocking_dynamic.pdf")
    # FrameBlockingPlot(e, args).frame_energy("blocking_dynamic_energy.pdf")
    # FrameBlockingPlot(e, args).fixed_blocksize("blocking_fixed.pdf")

    ###########################
    # With corrections + gain #
    ###########################

    # e = Encoder(do_corrections=("gain", "shift", "bias"))
    # e.load_file(Path(args.input_files[0]))
    # e.encode()

    # CorrectionsPlot(e, args).real("corrected_all_global.pdf")

    ###################
    # Straw2 NN plots #
    ###################

    e = Encoder(do_corrections=())
    e.load_file(Path(args.input_files[0]))
    e.encode()
    # nn_kwargs = {
    #     "model_order": 32,
    #     "model_path": "checkpoint_fulltrain100_o32_bs16384_4.pth",
    # }
    # nn_kwargs = {
    #     "model_order": 16,
    #     "model_path": "checkpoint_fulltrain100_o16_bs16384_10.pth",
    # }
    # nn_kwargs = {
    #     "model_order": 16,
    #     "model_path": "checkpoints/ami_o16_bs16384_10.pth",
    # }
    # nn_kwargs = {
    #     "model_order": 16,
    #     "model_path": "checkpoints/music_o16_bs16384_10.pth",
    # }
    # nn_kwargs = { # usef for most plots
    #     "model_order": 16,
    #     "model_path": "checkpoints/final_ami_alt2_o16_bs16384_3.pth",
    # }
    # nn_kwargs = {
    #     "model_order": 16,
    #     "model_path": "checkpoints/alt2_o16_bs16384_3.pth",
    # }
    # nn_kwargs = {
    #     "model_order": 16,
    #     "model_path": "eval-checkpoints/ami_o16_bs16384.pth",
    # }


    # LPCPlot(e, args).prediction_comparison("lpc_prediction_comparison.pdf")
    # LPCPlot(e, args).residual_hist_comparison("lpc_residual_hist_comparison.pdf")
    # NNPlot(e, args, **nn_kwargs).prediction_comparison("nn_prediction_comparison.pdf")
    # NNPlot(e, args, **nn_kwargs).residual_hist("nn_residual_hist.pdf")
    # NNPlot(e, args, **nn_kwargs).residual_hist_full("nn_residual_hist_full.pdf")
    # NNPlot(e, args, **nn_kwargs).complexity_layers("nn_complexity_layers.pdf", repeat=2)
    # NNPlot(e, args, **nn_kwargs).complexity_channels("nn_complexity_channels.pdf", repeat=10)
    # NNPlot(e, args, **nn_kwargs).complexity_order("nn_complexity_order.pdf", repeat=10)

    ############################
    # Straw2 residual NN plots #
    ############################

    # nn_kwargs = { # used for most plots
    #     "model_order": 16,
    #     "model_path": "checkpoints/alt2_residuals_ami_o16_bs16384_6.pth",
    # }
    nn_kwargs = {
        "model_order": 16,
        "model_path": "eval-checkpoints/ami_o16_bs16384_resid.pth",
    }
    # NNPlot(e, args, **nn_kwargs).reprediction_comparison("renn_residual_hist.pdf")
    # NNPlot(e, args, **nn_kwargs).residual_hist_full("renn_residual_hist_full.pdf", pred_type="residual")
    # NNPlot(e, args, **nn_kwargs).complexity_order("renn_complexity_order.pdf", repeat=20, orders=(4, 8, 16, 32, 64, 128, 256, 512), residual=True)
