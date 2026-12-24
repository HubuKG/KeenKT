"""Evaluate the best validation checkpoint on the held-out student split."""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from datasets import init_test_datasets
from models.evaluate_model import evaluate, evaluate_question
from models.init_model import load_model
from utils.runtime import file_digest, load_data_config, resolve_device


def restore(save_dir, device="auto", data_dir=None):
    config = json.loads((Path(save_dir) / "config.json").read_text(encoding="utf-8"))
    params = config["params"]
    model_config = dict(config["model_config"])
    for key in ("learning_rate", "l2", "batch_size", "num_epochs"):
        model_config.pop(key, None)
    model_config["seq_len"] = config["train_config"]["seq_len"]
    data = load_data_config(params["dataset_name"], data_dir)
    for key in ("num_c", "num_q", "maxlen"):
        if data.get(key) != config["data_config"].get(key):
            raise ValueError(f"Incompatible dataset: {key} differs from the training configuration.")
    for filename, expected in config["data_config"].get("train_sha256", {}).items():
        path = Path(data["dpath"]) / filename
        if not path.is_file() and not model_config.get("context_columns"):
            continue  # Ordinary checkpoints can also be deployed with only test data.
        if file_digest(path) != expected:
            raise ValueError(f"The training split or vocabulary has changed: {filename}")
    model = load_model(params["model_name"], model_config, data, params["emb_type"],
                       save_dir, device=resolve_device(device))
    print(f"Loaded {params['model_name']} on {next(model.parameters()).device} | "
          f"{params['dataset_name']} | fold {params['fold']} | {save_dir}")
    return model, data, params


def main(params):
    torch.set_num_threads(4)
    save_dir = Path(params["save_dir"]).expanduser()
    model, data, trained = restore(save_dir, params.get("device", "auto"), params.get("data_dir"))
    name = trained["model_name"]
    ordinary = params.get("standard_only", False) or model.context is not None
    loaders = init_test_datasets(data, name, params["bz"], standard_only=ordinary)
    if model.context is not None:
        from datasets.context import prepare_evaluation
        print("Context is evaluated on ordinary sequences with a strictly lagged history.")
        prepare_evaluation(loaders[0].dataset, model, data, trained["fold"], test=True)
    result = {"test_sha256": file_digest(Path(data["dpath"]) / data["test_file"])}
    for prefix, loader in zip(("test", "window_test"), loaders[:2]):
        if loader is None:
            continue
        path = save_dir / f"{model.emb_type}_{prefix}_predictions.txt"
        auc, acc = evaluate(model, loader, name, save_path=path if params.get("save_predictions") else "")
        result.update({prefix + "auc": float(auc), prefix + "acc": float(acc),
                       prefix + "_n": int(loader.dataset.dori["smasks"].sum())})
        print(f"{prefix} AUC {auc:.6f} ACC {acc:.6f}")
    for prefix, loader in zip(("ori", "window"), loaders[2:]):
        if loader is None:
            continue
        path = save_dir / f"{model.emb_type}_{prefix}_question_predictions.txt"
        aucs, accs = evaluate_question(model, loader, name, params["fusion_type"].split(","),
                                       save_path=path if params.get("save_predictions") else "")
        result.update({prefix + "auc" + key: float(val) for key, val in aucs.items()})
        result.update({prefix + "acc" + key: float(val) for key, val in accs.items()})
    (save_dir / "test_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bz", "--batch_size", type=int, default=64)
    parser.add_argument("--save_dir", required=True, help="Directory with config.json and the best checkpoint")
    parser.add_argument("--device", choices=("auto", "mps", "cuda", "cpu"), default="auto")
    parser.add_argument("--data_dir", help="Override the preprocessed data folder")
    parser.add_argument("--fusion_type", default="early_fusion,late_fusion")
    parser.add_argument("--save_predictions", action="store_true", help="Also export per-sequence predictions")
    parser.add_argument("--standard_only", action="store_true", help="Only score the ordinary held-out test sequences")
    main(vars(parser.parse_args()))
