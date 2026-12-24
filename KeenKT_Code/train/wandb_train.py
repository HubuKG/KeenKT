"""Shared local training entry point. No W&B login or CUDA environment variables required."""
import json
import sys
from datetime import datetime
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from datasets import init_dataset4train
from models.init_model import init_model
from models.train_model import train_model
from utils.runtime import CONFIG_DIR, file_digest, load_data_config, resolve_device
from utils.utils import set_seed


def save_config(train_config, model_config, data_config, params, save_dir):
    config = dict(train_config=train_config, model_config=model_config,
                  data_config=data_config, params=params)
    (Path(save_dir) / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def main(params):
    params = dict(params)
    device = resolve_device(params.get("device", "auto"))
    torch.set_num_threads(4)
    set_seed(params["seed"])
    name = params["dataset_name"]
    model_name, emb_type, fold = params["model_name"], params["emb_type"], params["fold"]
    print(f"Training {model_name} on {device} | PyTorch {torch.__version__} | {name} | fold {fold}", flush=True)

    data = load_data_config(name, params.get("data_dir"))
    if not (Path(data["dpath"]) / data["train_valid_file"]).is_file():
        raise FileNotFoundError(f"Missing preprocessed sequences. Run data_preprocess.py --dataset_name {name}.")
    train_config = json.loads((CONFIG_DIR / "kt_config.json").read_text())["train_config"]
    train_config.update(
        batch_size=params.get("batch_size", 64),
        num_epochs=params["num_epochs"] if params.get("num_epochs") is not None else train_config["num_epochs"],
        bucket_size=params.get("bucket_size", 0),
        patience=params.get("patience", 10),
        seq_len=data.get("maxlen", train_config["seq_len"]),
        learning_rate=params["learning_rate"],
        device=str(device),
    )
    if min(train_config[k] for k in ("batch_size", "num_epochs", "patience")) < 1:
        raise ValueError("batch_size, num_epochs and patience must be positive")
    options = {"dataset_name", "model_name", "emb_type", "save_dir", "seed", "fold",
               "batch_size", "num_epochs", "learning_rate", "device", "patience", "run_name",
               "data_dir", "log_interval", "l2", "other_config", "bucket_size", "preset", "use_context"}
    model_config = {key: value for key, value in params.items() if key not in options}
    model_config["seq_len"] = train_config["seq_len"]
    for key in ["use_CL", "use_diffusion", "use_uncertainty_aug"]:
        model_config[key] = bool(model_config.get(key, True))

    train_loader, valid_loader = init_dataset4train(
        name, model_name, {name: data}, fold, train_config["batch_size"],
        augment=model_config["use_CL"] and model_config["use_uncertainty_aug"],
        bucket_size=train_config["bucket_size"],
    )
    if params.get("use_context"):
        from datasets.context import prepare_training
        print("Preparing training-only difficulty estimates and strictly lagged context", flush=True)
        columns, bins = prepare_training(train_loader.dataset, valid_loader.dataset, data, fold,
                                        irt=params["use_context"] == 2, practice=params["use_context"] == 3)
        model_config["context_columns"] = columns
    model = init_model(model_name, model_config, data, emb_type, device=device)
    if model.context is not None:
        model.context_bins.copy_(torch.from_numpy(bins))
    if model.difficulty is not None:
        model.difficulty.fit(train_loader.dataset, data)
    optimizer = torch.optim.Adam(model.parameters(), lr=params["learning_rate"], weight_decay=1e-5)
    run = params.get("run_name") or f"{name}_{model_name}_{emb_type}_fold{fold}_seed{params['seed']}_{datetime.now():%Y%m%d_%H%M%S}"
    ckpt_path = Path(params["save_dir"]).expanduser() / run
    ckpt_path.mkdir(parents=True, exist_ok=False)
    print(f"Model parameters on {next(model.parameters()).device} | save_dir={ckpt_path.resolve()}", flush=True)
    # Keep stored paths portable. predict.py resolves the current dataset at load time.
    data_snapshot = json.loads((CONFIG_DIR / "data_config.json").read_text())[name]
    source_files = [data["train_valid_file"]]
    if params.get("use_context"):
        source_files += [data["train_valid_original_file"], "keyid2idx.json"]
    data_snapshot["train_sha256"] = {
        filename: file_digest(Path(data["dpath"]) / filename) for filename in source_files
    }
    save_config(train_config, model_config, data_snapshot, params, ckpt_path)
    best = train_model(model, train_loader, valid_loader, train_config["num_epochs"],
                       optimizer, ckpt_path, fold=fold, patience=train_config["patience"],
                       log_interval=params.get("log_interval", 100))
    print(f"Best validation epoch {best['best_epoch']} | AUC {best['valid_auc']:.6f} | ACC {best['valid_acc']:.6f}")
    print(f"save_dir={ckpt_path.resolve()}")
    return best
