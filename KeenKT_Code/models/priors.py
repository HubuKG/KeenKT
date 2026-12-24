"""Optional question difficulty and past performance residual for KeenKT.

Training rows use estimates from *other* training folds. Evaluation always
uses a single table fitted to all training students in the current run.
Neither table construction nor feature extraction reads a held-out response.
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F


def _codes(labels):
    return pd.factorize(pd.Series(labels), use_na_sentinel=False)[0]


def item_groups(folder, dataset_name, size):
    """Fixed question descriptors. Never use attempt outcomes to group items."""
    items = np.arange(size)
    default = [items]
    if dataset_name not in ("algebra2005", "bridge2algebra2006", "assist2009"):
        return default
    folder = Path(folder)
    mapping = json.loads((folder / "keyid2idx.json").read_text(encoding="utf-8"))["questions"]
    if len(mapping) != size or set(mapping.values()) != set(range(size)):
        raise ValueError("Question IDs in keyid2idx.json disagree with data_config.json")
    names = sorted(mapping, key=mapping.get)
    if dataset_name == "assist2009":
        # These are static item attributes. No hints, scores or elapsed times.
        columns = ["problem_id", "template_id", "assistment_id", "answer_type", "original"]
        attributes = pd.read_csv(folder / "skill_builder_data_corrected_collapsed.csv",
                                 encoding="latin1", usecols=columns).drop_duplicates()
        if attributes["problem_id"].duplicated().any():
            raise ValueError("AS2009 item metadata varies between attempts")
        attributes = attributes.set_index("problem_id").loc[np.asarray(names, dtype=np.int64)]
        return default + [_codes(attributes[key]) for key in columns[1:]]

    def template(name):
        return re.sub(r"[0-9]+", "#", name)

    parts = [name.partition("----") for name in names]
    problems = [p for p, _, _ in parts]
    steps = [s for _, _, s in parts]
    return default + [_codes(values) for values in (
        problems, [template(p) for p in problems], steps, [template(s) for s in steps],
        [template(x) for x in names])]


def _statistics(columns, ids, labels, mask, size, width):
    """Smoothed binomial log odds and log exposure for each group."""
    if not np.any(mask):
        raise ValueError("No other training fold is available to estimate difficulty")
    outcome = labels[mask]
    global_rate = (outcome.sum() + 1.) / (len(outcome) + 2.)
    table = np.zeros((size, width), dtype=np.float32)
    selected = ids[mask]
    for j, values in enumerate(columns):
        group = values[selected]
        n = np.bincount(group, minlength=int(values.max()) + 1)
        hits = np.bincount(group, weights=outcome, minlength=len(n))
        rate = (hits + 4. * global_rate) / (n + 4.)
        table[:, 2*j] = np.log(rate / (1 - rate))[values]
        table[:, 2*j+1] = np.log1p(n)[values] / 4.
    return table


class DifficultyResidual(nn.Module):
    """Combine item priors with a student's strictly earlier responses.

    Only the two small evaluation tables and the group IDs need to be saved.
    Each row in the training loader carries a lookup index into the temporary,
    cross-fitted tables. New rows may never use the training mode by accident.
    """
    def __init__(self, n_concepts, n_questions):
        super().__init__()
        size = n_questions or n_concepts
        self.register_buffer("items", torch.zeros(size, 12))
        self.register_buffer("concepts", torch.zeros(n_concepts, 2))
        self.register_buffer("task", torch.arange(size))
        self.register_buffer("training_items", None, persistent=False)
        self.register_buffer("training_concepts", None, persistent=False)
        # Two statistics per descriptor, three histories with six features,
        # recent item/response details and the baseline-corrected student state.
        self.residual = nn.Sequential(nn.Linear(14 + 3*6 + 6, 64), nn.SiLU(),
                                      nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 1))
        self.prior_scale = nn.Parameter(torch.tensor(0.7))

    @torch.no_grad()
    def fit(self, dataset, data_config):
        """Fit on the training loader's rows only. Never open a test CSV."""
        records = dataset.dori
        folds = dataset.folds.numpy()
        if len(np.unique(folds)) < 2 or np.min(folds) < 0:
            raise ValueError("DifficultyResidual needs at least two training folds and no test rows")
        if "uid" in records:
            members = pd.DataFrame({"uid": records["uid"].numpy(), "fold": folds})
            if members.groupby("uid").fold.nunique().max() > 1:
                raise ValueError("A student occurs in more than one fold")
        c = records["cseqs"].numpy()
        q = records["qseqs"].numpy() if records["qseqs"].numel() else c
        labels = records["rseqs"].numpy()
        valid = (c >= 0) & (q >= 0) & ((labels == 0) | (labels == 1))
        # Repeated KCs of one answer should count only once for the item.
        first = valid if dataset.repeated is None else valid & ~dataset.repeated.numpy()
        groups = item_groups(data_config["dpath"], data_config["dataset_name"], self.items.size(0))
        self.task.copy_(torch.from_numpy(groups[min(1, len(groups)-1)]))
        unique, indices = np.unique(folds, return_inverse=True)
        dataset.prior_index = torch.as_tensor(indices, dtype=torch.long).reshape(-1, 1)

        def estimate(selected):
            include = selected[:, None]
            items = _statistics(groups, q, labels, first & include, self.items.size(0), 12)
            concepts = _statistics([np.arange(self.concepts.size(0))], c, labels, valid & include,
                                   self.concepts.size(0), 2)
            return items, concepts

        items, concepts = estimate(np.ones_like(folds, dtype=bool))
        self.items.copy_(torch.from_numpy(items))
        self.concepts.copy_(torch.from_numpy(concepts))
        item_parts, concept_parts = zip(*(estimate(folds != fold) for fold in unique))
        self.training_items = torch.from_numpy(np.stack(item_parts)).to(self.items.device)
        self.training_concepts = torch.from_numpy(np.stack(concept_parts)).to(self.items.device)

    def forward(self, q, c, r, history_mask, history_end, train_index=None):
        if train_index is None:
            items, concepts = self.items[q], self.concepts[c]
        else:
            if self.training_items is None:
                raise RuntimeError("Fit the cross-fitted item statistics before training")
            items = self.training_items[train_index, q]
            concepts = self.training_concepts[train_index, c]
        steps = torch.arange(c.size(1), device=c.device)
        previous = history_mask[:, 0]
        if history_end is not None:
            previous = previous & (history_end == steps).unsqueeze(1)
        same = c[:, :, None] == c[:, None, :]
        task = self.task[q]
        related = task[:, :, None] == task[:, None, :]
        base = items[..., 0]
        prior = base.sigmoid()
        response = r.float()
        observations = torch.stack((response, response-prior, prior*(1-prior)), dim=-1)
        features = [items, concepts]
        for visible in (previous, previous & same, previous & related):
            weight = visible.float()
            count = weight.sum(-1)
            right, error, variance = torch.bmm(weight, observations).unbind(-1)
            latest = (weight * (steps + 1)).amax(-1)
            last_r = F.pad(response, (1, 0)).gather(1, latest.long())
            features.append(torch.stack((
                torch.log1p(count), torch.log1p(right), torch.log1p(count - right),
                error / (variance + .8), last_r, (count > 0).float() / (steps + 1 - latest).clamp_min(1)
            ), dim=-1))
        last = (previous.long() * (steps + 1)).amax(-1)
        previous_score = F.pad(base, (1, 0)).gather(1, last)
        recent = previous.float() * torch.exp(-0.12 * (steps[:, None] - steps).clamp_min(0))
        hits, residual, uncertainty = torch.bmm(recent, observations).unbind(-1)
        features.append(torch.stack((
            previous_score, base - previous_score, hits / recent.sum(-1).clamp_min(1e-6),
            residual / (uncertainty + .5), torch.log1p(recent.sum(-1)), prior
        ), dim=-1))
        return self.prior_scale * base + self.residual(torch.cat(features, dim=-1)).squeeze(-1)
