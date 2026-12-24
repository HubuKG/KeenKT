"""CPU-resident data. Only the current batch is moved to the model's device."""
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


def _sequences(frame, column):
    rows = [np.fromstring(s, dtype=np.int64, sep=",") for s in frame[column]]
    return torch.from_numpy(np.stack(rows))


class KEENKTDataset(Dataset):
    """Read the requested student folds directly, ignoring stale device-specific pickles.

    'masks' marks valid transitions. 'smasks' is the subset to supervise or
    evaluate. A sliding window can contain a full history but only one target.
    """
    def __init__(self, file_path, input_type, folds, p=0.5, qtest=False, *, augment=True):
        super().__init__()
        self.input_type = input_type
        self.qtest = qtest
        self.p = p
        self.augment = augment and not qtest and -1 not in folds and p > 0
        frame = pd.read_csv(file_path)
        frame = frame[frame["fold"].isin(folds)]
        if frame.empty:
            raise ValueError(f"No sequences in {file_path} for folds {sorted(folds)}")
        self.folds = torch.tensor(frame["fold"].to_numpy(), dtype=torch.long)
        self.prior_index = None
        self.context = None
        if "concepts" not in input_type:
            raise ValueError("KeenKT requires concept IDs.")
        c = _sequences(frame, "concepts")
        r = _sequences(frame, "responses")
        select = _sequences(frame, "selectmasks")
        valid = (c >= 0) & ((r == 0) | (r == 1))
        masks = valid[:, :-1] & valid[:, 1:]
        self.dori = {
            "cseqs": c,
            "rseqs": r.float(),
            "masks": masks,
            "smasks": masks & (select[:, 1:] == 1),
        }
        if "uid" in frame:
            self.dori["uid"] = torch.tensor(frame["uid"].to_numpy(), dtype=torch.long)
        for key, column in (("qseqs", "questions"), ("tseqs", "timestamps"), ("utseqs", "usetimes")):
            available = column in (input_type if column == "questions" else frame)
            self.dori[key] = _sequences(frame, column) if available else torch.empty(0, dtype=torch.long)

        # Expanded concepts from one question share a response. For every
        # concept, history stops *before* the first concept of that attempt.
        self.history_end = None
        self.repeated = None
        if "is_repeat" in frame:
            repeated = _sequences(frame, "is_repeat") == 1
            self.repeated = repeated
            starts = torch.arange(c.size(1)).expand_as(c).masked_fill(repeated, 0)
            self.history_end = starts.cummax(dim=1).values

        if qtest:
            self.dqtest = {key: _sequences(frame, col)[:, 1:] for key, col in
                           (("qidxs", "qidxs"), ("rests", "rest"), ("orirow", "orirow"))}

    def __len__(self):
        return len(self.dori["rseqs"])

    def set_context(self, values):
        """Keep only scored rows in memory, and expand padding at collate time."""
        self.context = torch.from_numpy(values)
        self.context_offsets = np.r_[0, self.dori["smasks"].sum(1).numpy().cumsum()]
        if self.context_offsets[-1] != len(self.context):
            raise ValueError("Expected one context vector per scored event")

    def __getitem__(self, index):
        mask = self.dori["masks"][index]
        data = {"masks": mask, "smasks": self.dori["smasks"][index]}
        for key in ("qseqs", "cseqs", "rseqs", "tseqs", "utseqs"):
            seq = self.dori[key]
            if not seq.numel():
                data[key] = data["shft_" + key] = seq
                continue
            data[key] = seq[index, :-1] * mask
            data["shft_" + key] = seq[index, 1:] * mask
        if self.history_end is not None:
            data["history_end"] = self.history_end[index]
        if self.prior_index is not None:
            data["prior_index"] = self.prior_index[index]
        if self.context is not None:
            start, end = self.context_offsets[index:index + 2]
            values = self.context.new_zeros((mask.size(0), self.context.size(1)))
            values[data["smasks"]] = self.context[start:end]
            data["context"] = values
        if self.augment:
            # The release perturbed the first two events based on the LAST
            # label. Draw the perturbations independently of any future label.
            response = self.dori["rseqs"][index]
            flips = torch.zeros_like(response, dtype=torch.bool)
            flips[:2] = torch.rand(2) < self.p
            if self.history_end is not None:
                flips = flips[self.history_end[index]]
            augmented = torch.where(flips, 1 - response, response)
            data["r_aug"] = augmented[:-1] * mask
            data["shft_r_aug"] = augmented[1:] * mask
        if self.qtest:
            return data, {key: value[index] for key, value in self.dqtest.items()}
        return data


def change_random_A_to_B(lst, shft_lst, a, p):
    """Legacy augmentation helper, kept for callers of the original loader."""
    for i in range(1, len(lst)):
        if np.random.rand() < p and lst[i] == a:
            lst[i] = 1 - lst[i]
            shft_lst[i - 1] = 1 - shft_lst[i - 1]
            break
    return lst, shft_lst


class LengthBatchSampler:
    """Group training sequences by length to avoid multiplying through padding.

    Each row occurs exactly once per epoch. Shuffling only affects the order
    of training rows, never the contents of a row or the held-out split.
    """

    def __init__(self, dataset, batch_size, width):
        self.batch_size = batch_size
        buckets = {}
        lengths = dataset.dori["masks"].sum(1).tolist()
        for index, transitions in enumerate(lengths):
            buckets.setdefault(transitions // width, []).append(index)
        self.buckets = list(buckets.values())

    def __len__(self):
        return sum((len(group) + self.batch_size - 1) // self.batch_size for group in self.buckets)

    def __iter__(self):
        batches = []
        for group in self.buckets:
            permuted = [group[i] for i in torch.randperm(len(group)).tolist()]
            batches.extend(permuted[i:i + self.batch_size] for i in range(0, len(group), self.batch_size))
        for i in torch.randperm(len(batches)).tolist():
            yield batches[i]


def collate_trimmed(rows, width):
    """Trim only the right padding. Keep a small set of shapes on Metal."""
    from torch.utils.data import default_collate
    data = default_collate(rows)
    max_length = int(data["masks"].sum(1).max()) + 1
    stop = max(2, ((max_length + width - 1) // width) * width)
    return {key: value[:, :stop if key == "history_end" else stop - 1].contiguous()
            for key, value in data.items()}
