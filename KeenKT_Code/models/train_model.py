import json
import math
import time
from pathlib import Path
import torch
import torch.nn as nn
from torch.nn.functional import binary_cross_entropy
import numpy as np
from .evaluate_model import evaluate


def log_epoch_summary(
    epoch,
    train_loss,
    valid_auc,
    valid_acc,
    best_auc,
    best_acc,
    best_epoch,
    model_name,
    emb_type,
    save_dir,
    test_auc=-1,
    test_acc=-1,
    window_test_auc=-1,
    window_test_acc=-1
):
    print("=" * 80)
    print(f"Epoch: {epoch}")
    print(f"Train Loss: {train_loss:.6f}")
    print(f"Valid AUC: {valid_auc:.4f}, Valid ACC: {valid_acc:.4f}")
    print(f"Best AUC: {best_auc:.4f}, Best ACC: {best_acc:.4f} (Epoch {best_epoch})")
    print(f"Model: {model_name}, Embedding Type: {emb_type}")
    print(f"Save Directory: {save_dir}")
    print(f"Test AUC: {test_auc}, Test ACC: {test_acc}, Window Test AUC: {window_test_auc}, Window Test ACC: {window_test_acc}")
    print("=" * 80)

def cal_loss(model, ys, r, rshft, sm, preloss=None):
    model_name = model.model_name
    preloss = preloss if preloss is not None else []

    def _base_bce(y_pred, target, sm):
        # Static shape and float32 work on MPS. Only selected targets count.
        loss = binary_cross_entropy(y_pred.float(), target.masked_fill(~sm, 0).float(), reduction="none")
        return (loss * sm).sum() / sm.sum().clamp_min(1)

    if model_name in ["simplekt", "dkt", "sakt", "saint"]:
        return _base_bce(ys[0], rshft, sm)

    elif model_name in ["KeenKT", "KEENKT"]:
        if not ys:
            raise ValueError("KEENKT模型未返回有效输出，请检查forward方法")

        bce_loss = _base_bce(ys[0], rshft, sm)
        # KEENKT.forward already applied the independent CL and diffusion weights.
        return bce_loss + (ys[1].mean() if len(ys) > 1 else 0.0)

    elif model_name in ["akt"]:
        if len(ys) < 1 or len(preloss) < 1:
            raise ValueError("AKT模型输出结构不完整")
        return _base_bce(ys[0], rshft, sm) + preloss[0]

    else:
        raise ValueError(f"不支持的模型: {model_name}")

def model_forward(model, data):
    model_name = model.model_name
    device = next(model.parameters()).device
    dcur = {k: v.to(device) for k, v in data.items()}

    q, c, r = dcur["qseqs"], dcur["cseqs"], dcur["rseqs"]
    qshft, rshft, sm = dcur["shft_qseqs"], dcur["shft_rseqs"], dcur["smasks"]

    ys, preloss = [], []

    if model_name in ["simplekt"]:
        outputs = model(dcur, train=True)
        ys = [outputs[0][:, 1:]]

    elif model_name in ["KeenKT", "KEENKT"]:
        outputs = model(dcur, train=True)
        y_main, auxiliary, temp = outputs
        ys = [y_main[:, 1:], auxiliary]

    elif model_name in ["dkt"]:
        y = model(c.long(), r.long())
        y = (y * nn.functional.one_hot(qshft.long(), model.num_q)).sum(-1)[:, 1:]
        ys.append(y)

    elif model_name in ["akt"]:
        y, reg_loss = model(dcur["cseqs"].long(), dcur["rseqs"].long(), qshft.long())
        ys.append(y[:, 1:])
        preloss.append(reg_loss)

    loss = cal_loss(model, ys, r, rshft, sm, preloss)

    if model_name in ("KeenKT", "KEENKT"):
        return loss, temp.detach()
    return loss


def train_model(model, train_loader, valid_loader, num_epochs, optimizer,
                ckpt_path, test_loader=None, save_model=True, fold=None,
                patience=10, log_interval=100):
    """Select a checkpoint on validation AUC only, never on test performance."""
    directory = Path(ckpt_path)
    directory.mkdir(parents=True, exist_ok=True)
    best = {"valid_auc": -1., "valid_acc": -1., "best_epoch": 0}
    for epoch in range(1, num_epochs + 1):
        start = time.monotonic()
        model.train()
        losses, temps = [], []
        for step, batch in enumerate(train_loader):
            optimizer.zero_grad(set_to_none=True)
            result = model_forward(model, batch)
            if isinstance(result, tuple):
                loss, temp = result
                temps.append(temp)
            else:
                loss = result
            loss.backward()
            optimizer.step()
            losses.append(loss.detach())
            if log_interval and step % log_interval == 0:
                print(f"Epoch {epoch} | Batch {step}/{len(train_loader)} | "
                      f"Loss {loss.item():.5f} | LR {optimizer.param_groups[0]['lr']:.6g}", flush=True)

        train_loss = torch.stack(losses).mean().item()
        if not math.isfinite(train_loss):
            raise FloatingPointError(f"Non-finite train loss at epoch {epoch}")
        auc, acc = evaluate(model, valid_loader, model.model_name)
        if not math.isfinite(auc):
            raise ValueError("Validation AUC is undefined. Check the selected labels and fold.")
        row = dict(epoch=epoch, loss=train_loss, valid_auc=float(auc), valid_acc=float(acc),
                   seconds=round(time.monotonic() - start, 3))
        with (directory / "history.jsonl").open("a", encoding="utf-8") as log:
            print(json.dumps(row), file=log)
        if auc > best["valid_auc"] + 1e-4:
            best.update(valid_auc=float(auc), valid_acc=float(acc), best_epoch=epoch)
            if save_model:
                # CPU weights can be loaded on MPS, CUDA and CPU.
                path = directory / f"{model.emb_type}_model.ckpt"
                temporary = path.with_suffix(".tmp")
                torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, temporary)
                temporary.replace(path)
                (directory / "best.json").write_text(json.dumps(best, indent=2), encoding="utf-8")
                if temps:
                    np.savetxt(directory / "students_cov.txt", torch.cat(temps).cpu().numpy(), fmt="%.8g")
        print(f"Epoch {epoch} | {row['seconds']:.1f}s | Valid AUC {auc:.6f} ACC {acc:.6f} | "
              f"Best epoch {best['best_epoch']} AUC {best['valid_auc']:.6f} ACC {best['valid_acc']:.6f}", flush=True)
        if epoch - best["best_epoch"] >= patience:
            print(f"Early stopping after {patience} epochs without improvement.")
            break

    if save_model:
        state = torch.load(directory / f"{model.emb_type}_model.ckpt", map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        if test_loader is not None:
            best["test_auc"], best["test_acc"] = evaluate(model, test_loader, model.model_name)
    return best
