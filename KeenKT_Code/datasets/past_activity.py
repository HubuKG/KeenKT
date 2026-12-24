"""Optional raw activity features shared by KeenKT and the calibration branch."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import context


def side_data(data, z, *, edit=None, practice=False, held=0, extended=False):
    """Only previously completed actions or preassigned features are visible.

    edit optionally marks an intervention on suffixes in the validation set.
    This supports a feature audit starting at the unfiltered activity stream.
    """
    groups, now, prev = context.side_information(data, z)
    folder = Path(data["dpath"])
    uid = z.uid
    name = data["dataset_name"]
    ids = json.loads((folder / "keyid2idx.json").read_text(encoding="utf-8"))

    def history(tag, series):
        lag = pd.Series(np.asarray(series), dtype=float).groupby(uid, sort=False).shift()
        past = lag.groupby(uid, sort=False)
        now[tag + "_last"] = lag
        now[tag + "_ave"] = past.expanding().mean().to_numpy()
        now[tag + "_recent"] = past.rolling(5, min_periods=1).mean().to_numpy()

    if name in ("assist2009", "assist2015"):
        old = name == "assist2009"
        filename = ("skill_builder_data_corrected_collapsed.csv" if old
                    else "2015_100_skill_builders_main_problems.csv")
        fields = (["user_id", "correct", "order_id", "problem_id", "skill_id", "answer_type",
                   "assignment_id", "sequence_id", "first_action", "ms_first_response", "original",
                   "hint_count", "hint_total", "attempt_count"] if old
                  else ["user_id", "correct", "log_id", "sequence_id"])
        t = "order_id" if old else "log_id"
        d = pd.read_csv(folder / filename, encoding="latin1", usecols=fields, low_memory=False)
        d["uid"] = d.user_id.astype(str).map(ids["uid"])
        d["rank"] = d.uid.map(dict(zip(uid.unique(), range(uid.nunique()))))
        d = d.dropna(subset=["rank"]).sort_values(["rank", t], kind="stable").reset_index(drop=True)
        ok = d.skill_id.notna() if old else d.correct.isin([0, 1])
        items = d.loc[ok, "problem_id" if old else "sequence_id"].astype(str)
        order = items.map(ids.get("questions", ids["concepts"]))
        if not np.array_equal(order, z.q) or not np.array_equal(d.loc[ok, "uid"], uid):
            raise ValueError("Unexpected activity order or student split")
        if practice and name == "assist2015":
            from .practice import mastery
            mastery(z, d.loc[ok].reset_index(drop=True), now, held, edit=edit)
        if edit is not None:
            suffix = np.zeros(len(d), dtype=bool)
            suffix[ok] = edit
            suffix = pd.Series(suffix).groupby(d.uid).cummax()
            d.loc[suffix, "correct"] = 1 - d.loc[suffix, "correct"]
            d.loc[suffix, t] += 12345
            if old:
                for key in ("first_action", "ms_first_response", "hint_count", "attempt_count"):
                    d.loc[suffix, key] += 99
        raw = d.groupby("uid", sort=False)

        def aligned(values):
            return np.asarray(values)[ok]

        now["history_length"] = aligned(raw.cumcount())
        now["last_was_extra"] = aligned((~ok).groupby(d.uid).shift(fill_value=False))
        now["unfiltered_prior_r"] = aligned(raw.correct.shift())
        now["unfiltered_two_r"] = aligned(raw.correct.shift(2))
        now["earlier_gap"] = aligned(raw[t].diff().groupby(d.uid).shift())
        now["past_source"] = aligned(raw[t].shift())
        for width in [3, 12, 40]:
            past = raw.correct.shift().groupby(d.uid, sort=False)
            now["unfiltered_r" + str(width)] = aligned(past.rolling(width, min_periods=1).mean())
        same = z.groupby(["uid", "q"], sort=False)
        exposure = same.cumcount()
        groups["item_position"] = z.q.astype(str) + "-" + exposure.clip(upper=10).astype(str)
        hits = same.r.shift().fillna(0).groupby([uid, z.q]).cumsum()
        now["first_failures"] = exposure - hits
        switches = z.q.ne(z.q.groupby(uid).shift())
        now["item_streak"] = z.groupby(switches.cumsum()).cumcount()
        now["completed_per_topic"] = z.groupby("uid", sort=False).cumcount() / switches.groupby(uid).cumsum()
        streak = z.groupby(z.r.ne(z.r.groupby(uid).shift()).cumsum()).cumcount()
        now["r_streak"] = streak.groupby(uid).shift()
        now["initial_r"] = z.r.groupby(uid).shift().groupby(uid).ffill()
        if old:
            if d.loc[ok].groupby("problem_id").hint_total.nunique().max() > 1:
                raise ValueError("Hint inventory varies by attempt")
            now["num_available_hints"] = aligned(d.hint_total)
            for k in ["hint_count", "original", "ms_first_response", "first_action", "attempt_count"]:
                now["raw_last_" + k] = aligned(raw[k].shift())
            for k in ["assignment_id", "teacher_id", "template_id", "sequence_id", "assistment_id"]:
                v = pd.Series(np.asarray(groups[k]))
                now["same_" + k] = v.eq(v.groupby(uid).shift())
                now["continuous_" + k] = z.groupby(v.ne(v.groupby(uid).shift()).cumsum()).cumcount()
            for k in ["assignment_id", "teacher_id", "student_class_id", "template_id"]:
                groups[k + "_skill"] = pd.Series(groups[k]).astype(str) + "-" + z.c.astype(str)
            for k, v in [("fast", d.ms_first_response < 2000), ("hinting", d.hint_count > 0),
                         ("first_hints", d.first_action == 1), ("slow", d.ms_first_response > 50000)]:
                history(k, aligned(v))
            now["choice"] = aligned(d.answer_type == "choose_1")
            now["entry"] = aligned(d.answer_type == "fill_in_1")
        else:
            now["partial_count"] = aligned((~ok).groupby(d.uid).cumsum())
            now["prev_partial_score"] = aligned(d.correct.where(~ok).groupby(d.uid).shift().groupby(d.uid).ffill())
            history("long_gap", aligned(raw[t].diff() > 10000))
            history("quick_gap", aligned(raw[t].diff() < 30))
            history("same_skill", ~switches)
            history("unfiltered_skill", aligned(raw.sequence_id.shift().eq(d.sequence_id)))
            for w in [1, 2, 4, 8]:
                now["score_lag" + str(w)] = aligned(raw.correct.shift(w))
                now["gap_lag" + str(w)] = aligned(raw[t].diff().groupby(d.uid).shift(w))
    elif name == "algebra2005":
        keys = ["Anon Student Id", "Problem Hierarchy", "Problem View", "Step Start Time", "First Transaction Time",
                "Step End Time", "Step Duration (sec)", "Incorrects", "Hints", "KC(Default)",
                "Opportunity(Default)", "Correct First Attempt", "Step Name", "Problem Name"]
        raw = pd.read_table(folder / "algebra_2005_2006_train.txt", usecols=keys, low_memory=False)
        if extended:
            from .extra_activity import add_untagged
            unfiltered = raw
        raw = raw.dropna(subset=["Anon Student Id", "KC(Default)", "First Transaction Time"])
        raw = raw[raw["Correct First Attempt"].isin([0, 1])].copy()
        q = raw["Problem Name"] + "----" + raw["Step Name"]
        raw["question"] = q.str.replace("_", "####", regex=False).str.replace(",", "@@@@", regex=False)
        d = context._align(raw, ids, z, "Anon Student Id", "question", "First Transaction Time")
        groups["unit"] = d["Problem Hierarchy"]
        groups["combo"] = d["KC(Default)"]
        groups["unit_skill"] = d["Problem Hierarchy"] + "__" + d["KC(Default)"]
        if practice:
            from .practice import steps
            steps(z, d, groups, now, held, edit=edit)
        now["view"] = d["Problem View"]
        now["opportunity"] = d["Opportunity(Default)"].str.split("~~").str[0].astype(float)
        now["stepchars"] = d["Step Name"].str.len()
        for k in ["problem", "family", "step", "kind", "pattern", "unit", "combo"]:
            v = pd.Series(groups[k])
            now["same_" + k] = v.eq(v.groupby(uid).shift())
            now["consecutive_" + k] = z.groupby(v.ne(v.groupby(uid).shift()).cumsum()).cumcount()
        for i, pattern in enumerate([r"\d+", r"\b0\b", r"\b1\b", r"[xX]", r"-", r"\+", r"/",
                                     r"\*", r"\b[A-Z]\d+", r" ", r"\?"]):
            now["pattern" + str(i)] = d["Step Name"].str.count(pattern)
        end = pd.to_datetime(d["Step End Time"]).astype("int64") // 1000000
        first = pd.to_datetime(d["First Transaction Time"]).astype("int64") // 1000000
        if edit is not None:
            first.loc[edit] += 123456
            end.loc[edit] += 456789
        for k in ["Hints", "Incorrects", "Step Duration (sec)"]:
            # Restrict inputs to completed earlier events. history() shifts once more.
            if edit is not None:
                d.loc[edit, k] += 99
            observed = d[k].groupby(uid).shift().where(end.groupby(uid).shift() <= first)
            history("earlier_" + k, observed)
        history("revisit", d["Problem View"] > 1)
    else:
        raise ValueError("Unknown booster dataset")
    if extended and name == "algebra2005":
        add_untagged(unfiltered, ids, z, now, edit)
    if extended and name == "assist2015":
        from .extra_activity import add_transfer
        add_transfer(z, now, held)
    if edit is not None:
        prev = {k: np.where(edit, np.nan_to_num(np.asarray(v)) + 123., v) for k, v in prev.items()}
    return groups, now, prev


def audit(data, events, *, irt=False, practice=False, held=0, extended=False):
    """Reconstruct this branch from altered post-attempt fields and labels."""
    rows = events[events["first"]].reset_index(drop=True)
    by = rows.groupby("uid", sort=False)
    index, mid = by.cumcount(), by.r.transform("size") // 2
    edit = ((rows.fold == held) & (index >= mid)).to_numpy()
    lookup = events.attempt.to_numpy()
    check = ((rows.fold == held) & (index <= mid)).to_numpy()[lookup] & events.score.to_numpy()

    def build(source, change=None):
        primary = source[source["first"]].reset_index(drop=True)
        side = side_data(data, primary, edit=change, practice=practice, held=held, extended=extended)
        frame = context.build_features(source, held, *side, irt=irt)
        return frame.loc[check].to_numpy(copy=True)

    before = build(events)
    altered = events.copy()
    mask = edit[lookup]
    altered.loc[mask, "r"] = 1 - altered.loc[mask, "r"]
    if "time" in altered:
        altered.loc[mask, "time"] += 12345.
    after = build(altered, edit)
    if not check.any() or not np.array_equal(before, after, equal_nan=True):
        raise AssertionError("Changing a current or future action affected a visible feature")
    return {"rows": int(check.sum()), "columns": before.shape[1], "changed": 0}
