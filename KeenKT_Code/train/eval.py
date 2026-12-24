"""Optional multi-step evaluation using this checkout's model, without a pykt install."""
import argparse
from pathlib import Path

if __package__:
    from .predict import restore
else:
    from predict import restore
from models.evaluate_model import evaluate_splitpred_question


def main(params):
    directory = Path(params["save_dir"]).expanduser()
    model, data, trained = restore(directory, params.get("device", "auto"), params.get("data_dir"))
    if model.context is not None:
        raise ValueError("The optional contextual residual uses ordinary one-step histories. Use predict.py.")
    path = directory / f"{model.emb_type}_test_ratio{params['train_ratio']}_{params['use_pred']}_predictions.txt"
    results = evaluate_splitpred_question(
        model, data, Path(data["dpath"]) / params["test_filename"], trained["model_name"],
        path, bool(params["use_pred"]), params["train_ratio"], bool(params["atkt_pad"])
    )
    print(results)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--save_dir", required=True)
    parser.add_argument("--device", choices=("auto", "mps", "cuda", "cpu"), default="auto")
    parser.add_argument("--data_dir")
    parser.add_argument("--test_filename", default="test.csv")
    parser.add_argument("--use_pred", type=int, choices=(0, 1), default=0)
    parser.add_argument("--train_ratio", type=float, default=0.9)
    parser.add_argument("--atkt_pad", type=int, default=0)
    main(vars(parser.parse_args()))
