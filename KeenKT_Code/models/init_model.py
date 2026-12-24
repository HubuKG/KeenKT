import torch
from pathlib import Path
import re

if "." in (__package__ or ""):
    from ..utils.runtime import resolve_device
else:
    from utils.runtime import resolve_device

from .KeenKT import KEENKT

# from .folibikt import folibiKT




def init_model(model_name, model_config, data_config, emb_type, device="auto"):
    device = resolve_device(device)
    if model_name == "dkt":
        model = DKT(data_config["num_c"], **model_config, emb_type=emb_type, emb_path=data_config["emb_path"]).to(device)
    elif model_name == "sakt":
        model = SAKT(data_config["num_c"],  **model_config, emb_type=emb_type, emb_path=data_config["emb_path"]).to(device)
    elif model_name == "saint":
        model = SAINT(data_config["num_q"], data_config["num_c"], **model_config, emb_type=emb_type, emb_path=data_config["emb_path"]).to(device)
    elif model_name == "akt":
        model = AKT(data_config["num_c"], data_config["num_q"], **model_config, emb_type=emb_type, emb_path=data_config["emb_path"]).to(device)
    elif model_name == "iekt":
        model = IEKT(num_q=data_config['num_q'], num_c=data_config['num_c'],
                max_concepts=data_config['max_concepts'], **model_config, emb_type=emb_type, emb_path=data_config["emb_path"],device=device).to(device)
    elif model_name == "simplekt":
        model = simpleKT(data_config["num_c"], data_config["num_q"], **model_config, emb_type=emb_type, emb_path=data_config["emb_path"]).to(device)
    elif model_name in ("KeenKT", "KEENKT"):
        model = KEENKT(data_config["num_c"], data_config["num_q"], **model_config, emb_type=emb_type, emb_path=data_config["emb_path"]).to(device)
    else:
        # print("The wrong model name was used...")
        return None
    return model

def checkpoint_path(ckpt_path, emb_type):
    directory = Path(ckpt_path)
    if directory.is_file():
        return directory
    current = directory / f"{emb_type}_model.ckpt"
    if current.is_file():
        return current
    # The release wrote a new .pth only on each validation improvement.
    older = {}
    for candidate in directory.glob("*_epoch*.pth"):
        match = re.fullmatch(r"keenkt(?:_fold[0-9]+)?_epoch([0-9]+)", candidate.stem, re.I)
        if match:
            older[int(match.group(1))] = candidate
    if not older:
        raise FileNotFoundError(f"Missing checkpoint: {current}")
    return older[max(older)]


def load_model(model_name, model_config, data_config, emb_type, ckpt_path, device="auto"):
    model = init_model(model_name, model_config, data_config, emb_type, device=device)
    path = checkpoint_path(ckpt_path, emb_type)
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model
