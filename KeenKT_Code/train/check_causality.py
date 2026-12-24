"""Perturb held-out validation histories and check the saved model's causal contract."""
import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

if __package__:
    from .predict import restore
else:
    from predict import restore
from datasets.KeenKT_dataloader import KEENKTDataset


@torch.no_grad()
def audit(model, loader, tolerance=1e-6):
    device = next(model.parameters()).device
    model.eval()
    deltas = {"current": [], "future": [], "past": []}
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        valid_steps = batch["masks"].long().sum(dim=1)
        enough = valid_steps >= 2
        midpoint = (valid_steps // 2).clamp_min(1)
        r = torch.cat((batch["rseqs"][:, :1], batch["shft_rseqs"]), dim=1)
        pos = torch.arange(r.size(1), device=device)[None, :]
        # One question may be represented by several concept tokens.
        groups = batch.get("history_end", pos.expand_as(r))
        selected = groups.gather(1, midpoint[:, None])

        def predict(answers):
            edited = dict(batch, rseqs=answers[:, :-1] * batch["masks"],
                          shft_rseqs=answers[:, 1:] * batch["masks"])
            return model(edited).gather(1, midpoint[:, None]).flatten()

        original = predict(r)
        for label, mask in (("current", groups == selected), ("future", groups > selected),
                            ("past", groups < selected)):
            changes = (original - predict(torch.where(mask, 1 - r, r))).abs()
            changed_valid = (mask & (pos <= valid_steps[:, None])).any(dim=1)
            deltas[label].append(changes.cpu()[(enough & changed_valid).cpu()])

    result = {}
    for name, values in deltas.items():
        delta = torch.cat(values)
        if delta.numel() == 0 or not torch.isfinite(delta).all():
            raise ValueError(f"No usable finite differences for {name}")
        result[name] = {"n": delta.numel(), "changed": int((delta > tolerance).sum()),
                        "mean_abs": float(delta.mean()), "max_abs": float(delta.max())}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save_dir", type=Path, required=True)
    parser.add_argument("--data_dir")
    parser.add_argument("--device", choices=("auto", "mps", "cuda", "cpu"), default="auto")
    parser.add_argument("--count", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=32)
    args = parser.parse_args()
    if args.count < 1 or args.batch_size < 1:
        parser.error("--count and --batch_size must be positive")
    torch.set_num_threads(4)
    model, data, trained = restore(args.save_dir, args.device, args.data_dir)
    dataset = KEENKTDataset(Path(data["dpath"]) / data["train_valid_file"],
                            data["input_type"], {trained["fold"]}, augment=False)
    feature_check = None
    if model.context is not None:
        from datasets.context import prepare_evaluation
        feature_check = prepare_evaluation(dataset, model, data, trained["fold"], test=False, verify=True)
    subset = Subset(dataset, range(min(len(dataset), args.count)))
    result = audit(model, DataLoader(subset, batch_size=args.batch_size))
    if feature_check is not None:
        result["recomputed_context"] = feature_check
    output = json.dumps(result, indent=2)
    print(output)
    (args.save_dir / "causality.json").write_text(output, encoding="utf-8")
    if result["current"]["changed"] or result["future"]["changed"]:
        raise SystemExit("Causality check failed: predictions depend on current/future responses.")
    if not result["past"]["changed"]:
        raise SystemExit("No response to past edits. The positive control is inconclusive.")


if __name__ == "__main__":
    main()
