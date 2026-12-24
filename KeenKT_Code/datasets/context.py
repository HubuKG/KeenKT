"""Causal features for the optional contextual predictor.

Rows are grouped by *attempt* before looking up the previous answer. All
concepts attached to an attempt see the same past. The student ID is a
partition key, never a model feature. The uncut CSV supplies history across
the 200-event boundary. Only the release's usual targets are scored.
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


def timeline(data, fold, *, test=False):
    path = Path(data["dpath"])
    frame = pd.read_csv(path / data["train_valid_original_file"])
    if test:
        held = pd.read_csv(path / data["test_original_file"])
        if set(frame.uid) & set(held.uid) or set(held.fold) != {-1}:
            raise ValueError("Test student overlap or invalid test folds")
        frame = pd.concat([frame.loc[frame.fold != fold], held], ignore_index=True)
    if not frame.uid.is_unique:
        raise ValueError("Expected one uncut sequence per student")
    lens = frame.responses.str.count(",").to_numpy() + 1
    offsets = np.repeat(lens.cumsum()-lens, lens)
    position = np.arange(lens.sum()) - offsets
    width = data["maxlen"]
    retained = np.repeat(lens, lens) - position // width * width >= data["min_seq_len"]

    def flat(key):
        return np.concatenate([np.fromstring(row, sep=",", dtype=np.int64) for row in frame[key]])

    first = flat("is_repeat") == 0 if "is_repeat" in frame else np.ones(len(position), dtype=bool)
    if not first[np.r_[0, lens.cumsum()[:-1]]].all():
        raise ValueError("An uncut history must begin with an original event")
    c = flat("concepts")
    q = flat("questions") if "questions" in frame else c
    events = pd.DataFrame({
        "uid": np.repeat(frame.uid.to_numpy(), lens), "fold": np.repeat(frame.fold.to_numpy(), lens),
        "c": c, "q": q, "r": flat("responses"), "first": first, "attempt": np.cumsum(first)-1,
        "score": retained & (position % width != 0),
    })
    if "timestamps" in frame:
        events["time"] = flat("timestamps") / 1000.
    if not events.r.isin([0, 1]).all():
        raise ValueError("Invalid responses in the original CSV")
    return events


def _align(raw, ids, z, student, item, order):
    """Align by student and chronological item order, without matching on outcomes."""
    raw = raw.copy()
    raw["index_in_file"] = np.arange(len(raw))
    raw["uid"] = raw[student].astype(str).map(ids["uid"])
    raw["order"] = raw.uid.map(dict(zip(z.uid.unique(), range(z.uid.nunique()))))
    raw = raw.dropna(subset=["order"]).sort_values(["order", order, "index_in_file"]).reset_index(drop=True)
    mapped = raw[item].astype(str).map(ids.get("questions", ids["concepts"]))
    if not np.array_equal(raw.uid, z.uid) or not np.array_equal(mapped, z.q):
        raise ValueError("Raw item metadata cannot be aligned with the current student split")
    return raw


def side_information(data, z):
    """Return pre-assigned descriptors and post-attempt signals separately.

    Post-attempt signals must be shifted before they can be used. No current
    response, correctness time, answer ID or final sequence size is a feature.
    """
    folder = Path(data["dpath"])
    name = data["dataset_name"]
    if name not in ("algebra2005", "bridge2algebra2006", "assist2009", "assist2015", "nips_task34"):
        return {}, {}, {}
    ids = json.loads((folder / "keyid2idx.json").read_text(encoding="utf-8"))
    groups, current, completed = {}, {}, {}
    if name in ("algebra2005", "bridge2algebra2006"):
        questions = sorted(ids["questions"], key=ids["questions"].get)
        parts = [s.partition("----") for s in questions]
        steps = [s for _, _, s in parts]
        tasks = [p for p, _, _ in parts]
        template = lambda s: re.sub(r"[0-9]+", "#", s)
        for k, values in {
            "problem": tasks, "family": [template(p) for p in tasks], "step": steps,
            "kind": [template(s) for s in steps], "pattern": [template(q) for q in questions],
        }.items():
            groups[k] = pd.factorize(pd.Series(values))[0][z.q]
        for i, pattern in enumerate([r"\d+", r"[a-zA-Z]", r"[+*/=-]", r"\.", r"\(", r"="]):
            current["shape_"+str(i)] = np.asarray([len(re.findall(pattern, step)) for step in steps])[z.q]
        current["characters"] = np.asarray([len(s) for s in steps])[z.q]
    elif name == "assist2009":
        keys = ["user_id", "order_id", "problem_id", "skill_id", "template_id", "assistment_id",
                "teacher_id", "school_id", "student_class_id", "assignment_id", "sequence_id",
                "original", "tutor_mode", "answer_type", "position", "attempt_count", "first_action",
                "overlap_time", "ms_first_response", "hint_count", "hint_total"]
        raw = pd.read_csv(folder / "skill_builder_data_corrected_collapsed.csv", encoding="latin1",
                          usecols=keys, low_memory=False)
        raw = raw.dropna(subset=["user_id", "order_id", "problem_id", "skill_id"])
        raw = _align(raw, ids, z, "user_id", "problem_id", "order_id")
        for key in ["template_id", "assistment_id", "answer_type", "original", "sequence_id",
                    "school_id", "teacher_id", "student_class_id", "assignment_id"]:
            groups[key] = raw[key]
        current["original"] = raw.original
        current["tutor"] = raw.tutor_mode.eq("tutor")
        current["position"] = raw.position
        for key in ["ms_first_response", "hint_count", "hint_total", "first_action", "attempt_count", "overlap_time"]:
            completed[key] = np.log1p(raw[key].clip(lower=0).fillna(0))
        completed["order_gap"] = np.log1p(raw.order_id.groupby(z.uid).diff().fillna(0))
    elif name == "assist2015":
        raw = pd.read_csv(folder / "2015_100_skill_builders_main_problems.csv")
        raw = raw.dropna(subset=["user_id", "log_id", "sequence_id", "correct"])
        raw = raw.sort_values(["user_id", "log_id"], kind="stable")
        binary = raw.correct.isin([0, 1])
        raw["partials"] = (~binary).groupby(raw.user_id).cumsum()
        raw = _align(raw.loc[binary], ids, z, "user_id", "sequence_id", "log_id")
        completed["previous_log"] = raw.log_id
        completed["gap"] = np.log1p(raw.log_id.groupby(z.uid).diff().fillna(0))
        completed["partials"] = raw.partials
        completed["partial_gap"] = raw.partials.groupby(z.uid).diff().fillna(0)
    elif name == "nips_task34":
        raw = pd.read_csv(folder / "train_task_3_4.csv",
                          usecols=["QuestionId", "UserId", "AnswerId", "AnswerValue"])
        meta = pd.read_csv(folder / "metadata/answer_metadata_task_3_4.csv",
                           usecols=["AnswerId", "DateAnswered", "GroupId", "QuizId", "SchemeOfWorkId"])
        raw = raw.merge(meta, on="AnswerId", how="left", sort=False, validate="one_to_one")
        raw = _align(raw, ids, z, "UserId", "QuestionId", "DateAnswered")
        for key in ["GroupId", "QuizId", "SchemeOfWorkId"]:
            groups[key] = raw[key]
        for option in range(1, 5):
            completed["choice_"+str(option)] = raw.AnswerValue.eq(option).astype(int)
    return groups, current, completed


def _estimate(key, labels, folds, first, held, smoothing=4.):
    """Training rows exclude both the validation fold and their own fold."""
    key = np.asarray(key, dtype=np.int64)
    fit = (folds != held) & first
    if not fit.any() or np.any(key < 0):
        raise ValueError("Need nonempty training rows and nonnegative group indices")
    size = int(key.max())+1
    count = np.bincount(key[fit], minlength=size)
    right = np.bincount(key[fit], weights=labels[fit], minlength=size)
    n, success = count[key], right[key]
    mean = np.full(len(key), (right.sum()+1)/(count.sum()+2))
    for fold in np.unique(folds[fit]):
        own = folds == fold
        exclude = fit & own
        if exclude.sum() == fit.sum():
            raise ValueError("Need two or more training folds for cross-fitting")
        n[own] -= np.bincount(key[exclude], minlength=size)[key[own]]
        success[own] -= np.bincount(key[exclude], weights=labels[exclude], minlength=size)[key[own]]
        mean[own] = (right.sum()-labels[exclude].sum()+1)/(count.sum()-exclude.sum()+2)
    return n, (success+smoothing*mean)/(n+smoothing)


def build_features(events, held, groups, current, completed, *, irt=False):
    """Each output row depends only on assigned items and earlier attempts."""
    z = events[events["first"]].copy().reset_index(drop=True)
    if irt:
        from .irt import enrich
        groups, current, completed = enrich(z, held, groups, dict(current), completed)
    target = events.r.to_numpy()
    lookup = events.attempt.to_numpy()
    first = events["first"].to_numpy()
    folds = events.fold.to_numpy()
    if not np.array_equal(z.r.to_numpy()[lookup], target):
        raise ValueError("Concept siblings must agree on the answer")
    out = {}

    def add(key, values):
        out[key] = np.asarray(values, dtype=np.float32)[lookup]

    def lag_features(key, vector):
        # Shift before every operation, including rolling and expanding means.
        previous = pd.Series(np.asarray(vector)).groupby(z.uid, sort=False).shift()
        by_user = previous.groupby(z.uid, sort=False)
        add(key+"_prev", previous)
        add(key+"_second", by_user.shift())
        add(key+"_mean", by_user.cumsum()/np.maximum(by_user.cumcount(), 1))
        add(key+"_last6", by_user.rolling(6, min_periods=1).mean().to_numpy())

    z["concept"] = z.c
    z["item"] = z.q
    for key, values in groups.items():
        z[key] = pd.factorize(pd.Series(values), use_na_sentinel=False)[0]
    for key, values in current.items():
        add(key, values)
    for key, values in completed.items():
        lag_features(key, values)

    for key in ["item", "concept", *groups]:
        is_concept = key == "concept"
        ids = events.c.to_numpy() if is_concept else z[key].to_numpy()[lookup]
        n, estimate = _estimate(ids, target, folds, np.ones_like(first) if is_concept else first,
                                held, 12. if is_concept else 4.)
        out[key+"_exposure"] = n.astype(np.float32)
        out[key+"_estimate"] = estimate.astype(np.float32)
        if key == "item":
            z["difficulty"] = estimate[first]
    out["concept_id"] = events.c.to_numpy(dtype=np.float32)
    add("number_concepts", np.bincount(lookup))
    g = z.groupby("uid", sort=False)
    z["step_index"] = g.cumcount()
    z["surprise"] = z.r - z.difficulty
    z["variance"] = z.difficulty * (1-z.difficulty)
    z["prev"] = g.r.shift()
    z["prev_error"] = g.surprise.shift()
    z["switch"] = z.c.ne(g.c.shift())
    z["run"] = z.switch.cumsum()
    z["streak"] = z.groupby(z.r.ne(z.prev).cumsum(), sort=False).cumcount()+1
    add("step_index", z.step_index)
    add("previous_streak", g.streak.shift())
    add("switch", z.switch)
    add("switches", g.switch.cumsum())
    add("contiguous", z.groupby("run", sort=False).cumcount())
    add("previous_prior", g.difficulty.shift())
    add("prior_change", z.difficulty - g.difficulty.shift())
    for lag in (1, 2, 3):
        add(f"past_{lag}", g.r.shift(lag))
    for width in (3, 10, 50):
        for col in ("prev", "prev_error"):
            add(f"{col}_{width}", g[col].rolling(width, min_periods=1).mean().to_numpy())
    if "time" in z:
        lag_features("time_gap", np.log1p(g.time.diff().clip(lower=0).fillna(0)))
        add("elapsed_before", g.time.shift()-g.time.transform("first"))

    for key in ["uid", "concept", "item", *groups]:
        by = z.uid if key == "uid" else [z.uid, z[key]]
        per = z.groupby(by, sort=False)
        count = per.cumcount()
        # All sums start from shifted inputs. No current target is subtracted
        # from a floating-point sum, which could leave a rounding side channel.
        def before(column):
            return per[column].shift().fillna(0).groupby(by, sort=False).cumsum()
        correct, error, variance = before("r"), before("surprise"), before("variance")
        add(key+"_count", count)
        add(key+"_right", correct)
        add(key+"_wrong", count-correct)
        add(key+"_rate", (correct+2)/(count+3))
        add(key+"_last", per.r.shift())
        add(key+"_recency", z.step_index-per.step_index.shift())
        add(key+"_adjusted", error/(count+3))
        add(key+"_elo", error/(variance+.8))
        add(key+"_difficulty", before("difficulty")/(count+1))
    return pd.DataFrame(out, copy=False)


def make_frame(data, fold, *, test=False, irt=False, practice=False):
    events = timeline(data, fold, test=test)
    primary = events[events["first"]].reset_index(drop=True)
    held = -1 if test else fold
    if practice:
        from .past_activity import side_data
        if data["dataset_name"] not in ("algebra2005", "assist2015"):
            raise ValueError("Practice features require AL2005 or AS2015")
        side = side_data(data, primary, practice=True, held=held)
    else:
        side = side_information(data, primary)
    features = build_features(events, held, *side, irt=irt)
    score = events.score.to_numpy()
    return (features.loc[score].reset_index(drop=True), events.r.to_numpy()[score],
            events.fold.to_numpy()[score] == held)


def fit_quantiles(frame, training):
    """Only training rows determine normalization, using bounded memory."""
    cuts = np.linspace(0., 1., 64)
    bins = []
    for values in frame.values.T:
        valid = values[training & np.isfinite(values)]
        bins.append(np.quantile(valid, cuts, method="nearest") if len(valid) else np.zeros(len(cuts)))
    return np.asarray(bins, dtype=np.float32)


def attach(dataset, frame, labels, selected, bins):
    """Require the exact ordinary target order and count before attaching features."""
    target = dataset.dori["rseqs"][:, 1:][dataset.dori["smasks"]].numpy()
    if not np.array_equal(labels[selected], target):
        raise ValueError("Context rows do not match the ordinary sequence targets")
    if bins.shape != (frame.shape[1], 64):
        raise ValueError("Context feature count differs from the saved model")
    output = np.empty((len(target), len(bins)), dtype=np.float32)
    for i, (column, edges) in enumerate(zip(frame, bins)):
        values = frame[column].to_numpy()[selected]
        rank = np.searchsorted(edges, values, side="left") + np.searchsorted(edges, values, side="right")
        output[:, i] = np.where(np.isfinite(values), rank/len(edges)-1., -1.5)
    dataset.set_context(output)


def prepare_training(train, validation, data, fold, *, irt=False, practice=False):
    if irt and data["dataset_name"] != "assist2009":
        raise ValueError("Rasch classroom calibration requires AS2009 metadata")
    frame, y, held = make_frame(data, fold, irt=irt, practice=practice)
    bins = fit_quantiles(frame, ~held)
    attach(train, frame, y, ~held, bins)
    attach(validation, frame, y, held, bins)
    return list(frame), bins


def prepare_evaluation(dataset, model, data, fold, *, test, verify=False):
    audit = None
    irt = "irt_task" in model.context_columns
    practice = bool({"previous_finished", "peers_25"}.intersection(model.context_columns))
    if verify and practice:
        from .past_activity import audit as check_activity
        audit = check_activity(data, timeline(data, fold, test=test), practice=True, held=-1 if test else fold)
    elif verify:
        events = timeline(data, fold, test=test)
        primary = events[events["first"]].reset_index(drop=True)
        side = side_information(data, primary)
        audit = audit_features(events, -1 if test else fold, *side, irt=irt)
        del events, primary, side
    frame, y, held = make_frame(data, fold, test=test, irt=irt, practice=practice)
    if list(frame) != model.context_columns:
        raise ValueError("The metadata or context fields have changed since training.")
    attach(dataset, frame, y, held, model.context_bins.detach().cpu().numpy())
    return audit


def audit_features(events, held, groups, current, completed, *, irt=False):
    """Rebuild feature vectors after replacing held-out suffixes.

    A static cache must not be used as evidence that feature generation is
    causal. Perturb the raw per-attempt signals and the response stream too.
    """
    primary = events[events["first"]].reset_index(drop=True)
    grouped = primary.groupby("uid", sort=False)
    index = grouped.cumcount()
    midpoint = grouped.r.transform("size") // 2
    suffix = ((primary.fold == held) & (index >= midpoint)).to_numpy()
    lookup = events.attempt.to_numpy()
    prefix = ((primary.fold == held) & (index <= midpoint)).to_numpy()[lookup]
    focus = prefix & events.score.to_numpy()
    if not focus.any():
        raise ValueError("No observed prefix to check")

    def sample(records, metadata):
        frame = build_features(records, held, groups, current, metadata, irt=irt)
        return frame.loc[focus].to_numpy(copy=True)

    before = sample(events, completed)
    edited = events.copy()
    changed = suffix[lookup]
    edited.loc[changed, "r"] = 1 - edited.loc[changed, "r"]
    if "time" in edited:
        edited.loc[changed, "time"] += 12345.
    altered = {key: np.where(suffix, np.nan_to_num(np.asarray(values)) + 123., values)
               for key, values in completed.items()}
    after = sample(edited, altered)
    difference = ~((before == after) | (np.isnan(before) & np.isnan(after)))
    if difference.any():
        raise AssertionError(f"Leaked post-attempt data into {int(difference.sum())} feature cells")
    return {"rows": len(before), "columns": before.shape[1], "changed": 0}
