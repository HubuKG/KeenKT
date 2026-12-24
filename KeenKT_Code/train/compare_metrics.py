"""Compare like-for-like held-out AUC and ACC against paper values on a 0-1 scale."""
import argparse
import json
import math
from pathlib import Path
from statistics import fmean, pstdev


def check_metric(values, reference, max_drop):
    if not 0 < reference <= 1 or not all(0 <= v <= 1 for v in values):
        raise ValueError("Pass AUC and ACC as finite values on a 0–1 scale.")
    actual = fmean(values)
    floor = reference * (1 - max_drop / 100)
    return {"paper": reference, "mean": actual, "std": pstdev(values),
            "change_pp": 100 * (actual - reference),
            "relative_change_pct": 100 * (actual - reference) / reference,
            "minimum": floor, "passed": actual >= floor or math.isclose(actual, floor, abs_tol=1e-12)}


def compare(folders, paper_auc, paper_acc, protocol="test", max_drop=3.0, expected_folds=None):
    if not 0 <= max_drop <= 100 or not folders:
        raise ValueError("Specify a valid tolerance and at least one run.")
    if protocol in ("test", "window_test"):
        keys = (protocol + "auc", protocol + "acc")
    else:
        group, kind = protocol.split("/", 1)
        if group not in ("ori", "window") or kind not in ("concepts", "early_preds", "late_mean", "late_vote", "late_all"):
            raise ValueError(f"Unknown protocol {protocol}")
        keys = (group + "auc" + kind, group + "acc" + kind)
    rows, signatures, digests = [], [], []
    for folder in folders:
        folder = Path(folder)
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        trained = config["params"]
        scores = json.loads((folder / "test_metrics.json").read_text(encoding="utf-8"))
        if config["data_config"].get("train_sha256"):
            digests.append(config["data_config"]["train_sha256"])
        model = dict(config["model_config"])
        model.setdefault("use_prior", 0)
        signatures.append((trained["dataset_name"], trained["model_name"], trained["emb_type"],
                           model, config["data_config"]["folds"],
                           config["train_config"].get("learning_rate"), config["train_config"].get("batch_size"),
                           config["train_config"].get("bucket_size"), trained["seed"], scores.get(protocol + "_n"),
                           config["train_config"].get("patience"), config["train_config"].get("num_epochs"),
                           scores.get("test_sha256")))
        rows.append({"fold": trained["fold"], "auc": scores[keys[0]], "acc": scores[keys[1]]})
    if any(sig != signatures[0] for sig in signatures) or any(d != digests[0] for d in digests):
        raise ValueError("Mixed datasets, model settings, evaluation sizes or seeds.")
    folds = [row["fold"] for row in rows]
    if len(folds) != len(set(folds)) or not set(folds).issubset(signatures[0][4]):
        raise ValueError("Duplicate or invalid validation fold.")
    if expected_folds is not None and len(folds) != expected_folds:
        raise ValueError(f"Expected {expected_folds} folds. Received {len(folds)}.")
    auc = check_metric([row["auc"] for row in rows], paper_auc, max_drop)
    acc = check_metric([row["acc"] for row in rows], paper_acc, max_drop)
    return {"dataset": signatures[0][0], "protocol": protocol, "training_digests": len(digests), "max_relative_drop_pct": max_drop,
            "folds": sorted(rows, key=lambda row: row["fold"]), "auc": auc, "acc": acc,
            "passed": auc["passed"] and acc["passed"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path, help="Directories already evaluated by predict.py")
    parser.add_argument("--paper_auc", type=float, required=True)
    parser.add_argument("--paper_acc", type=float, required=True)
    parser.add_argument("--protocol", default="test", help="test, window_test, ori/late_mean, window/early_preds, etc.")
    parser.add_argument("--max_drop", type=float, default=3.0)
    parser.add_argument("--expected_folds", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = compare(args.runs, args.paper_auc, args.paper_acc, args.protocol, args.max_drop, args.expected_folds)
    message = json.dumps(result, indent=2, allow_nan=False)
    print(message)
    if args.output:
        args.output.write_text(message, encoding="utf-8")
    raise SystemExit(0 if result["passed"] else 1)
