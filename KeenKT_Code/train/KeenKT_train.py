import argparse
if __package__:
    from .wandb_train import main
else:
    from wandb_train import main


def parse_args(argv=None):
    presets = argparse.ArgumentParser(add_help=False)
    presets.add_argument("--preset", choices=("release", "paper"), default="release",
                         help="Start from the release defaults or paper dimensions, NIG and CAP")
    selected, _ = presets.parse_known_args(argv)
    parser = argparse.ArgumentParser(parents=[presets])

    parser.add_argument("--dataset_name", type=str, default="assist2015")
    parser.add_argument("--model_name", choices=("KeenKT", "KEENKT"), default="KeenKT")
    parser.add_argument("--emb_type", choices=("stoc_qid", "qid", "qidaktrasch", "qid_scalar", "qid_norasch"), default="stoc_qid")
    parser.add_argument("--save_dir", type=str, default="saved_model")
    parser.add_argument("--run_name", help="New subfolder inside --save_dir, defaults to a timestamped name")
    parser.add_argument("--data_dir", help="Override the preprocessed dataset folder")
    parser.add_argument("--device", choices=("auto", "mps", "cuda", "cpu"), default="auto")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--bucket_size", type=int, default=0,
                        help="Optional length bin width, e.g. 32, to trim training padding")
    parser.add_argument("--num_epochs", "--epochs", type=int)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--log_interval", type=int, default=100)
    parser.add_argument("--se_ratio", type=int, default=16)
    parser.add_argument("--use_history", type=int, choices=(0, 1), default=0,
                        help="Add strictly past global and concept-specific practice statistics")
    parser.add_argument("--use_prior", type=int, choices=(0, 1), default=0,
                        help="Fit a question difficulty residual excluding each training student's fold")
    parser.add_argument("--use_context", type=int, choices=(0, 1, 2, 3), default=0,
                        help="1: contextual MLP. 2: include cross-fitted AS2009 Rasch and classroom priors. 3: AL2005/AS2015 practice.")
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--dropout", type=float, default=0.2)

    parser.add_argument("--d_model", type=int, default=256)
    parser.add_argument("--d_ff", type=int, default=512)
    parser.add_argument("--num_attn_heads", type=int, default=8)
    parser.add_argument("--n_blocks", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=1e-4)

    parser.add_argument("--final_fc_dim", type=int, default=256)
    parser.add_argument("--final_fc_dim2", type=int, default=256)
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--nheads", type=int, default=4)
    parser.add_argument("--loss1", type=float, default=0.5)
    parser.add_argument("--loss2", type=float, default=0.5)
    parser.add_argument("--loss3", type=float, default=0.5)
    parser.add_argument("--start", type=int, default=50)

    parser.add_argument("--use_CL", type=int, choices=(0, 1), default=1)
    parser.add_argument("--cl_weight", type=float, default=0.02)
    parser.add_argument("--use_uncertainty_aug", type=int, choices=(0, 1), default=1)

    parser.add_argument("--use_diffusion", type=int, choices=(0, 1), default=1)
    parser.add_argument("--diffusion_weight", type=float, default=0.08)
    parser.add_argument("--noise_level", type=float, default=0.3)

    parser.add_argument("--atten_type", choices=("w2", "dp", "nig"), default="w2")
    parser.add_argument("--kq_same", choices=(0, 1), type=int, default=1,
                        help="Share query/key projections (1) or learn them independently (0)")
    parser.add_argument("--cap_gamma", type=float, default=0.,
                        help="Confidence penalty on the L1 norm of each hidden variance vector")
    if selected.preset == "paper":
        # Section 4.1, with an explicit initialization for gamma (not specified
        # for all datasets). All defaults remain individually overridable.
        parser.set_defaults(d_model=128, d_ff=256, batch_size=128, learning_rate=0.001,
                            atten_type="nig", cap_gamma=0.001, kq_same=0)
    return parser.parse_args(argv)


def cli():
    main(vars(parse_args()))


if __name__ == "__main__":
    cli()
