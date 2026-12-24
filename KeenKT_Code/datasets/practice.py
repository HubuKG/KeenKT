"""Fold-local learning curves and step histories for optional calibration."""
import numpy as np
import pandas as pd

from .context import _estimate
from .irt import _intercepts, _sigmoid


def _prior(now, key, values, labels, folds, held, strength=8.):
    ids = pd.factorize(values, use_na_sentinel=False)[0]
    n, prob = _estimate(ids, np.asarray(labels, dtype=float), folds, np.ones(len(ids), bool), held, strength)
    now[key] = prob
    now[key + "_n"] = n
    return prob


def _past(values, by):
    return pd.Series(np.asarray(values)).groupby(by, sort=False).shift()


def _adjust(now, key, groups, answer, baseline):
    """Compute posterior ability updates from earlier errors only."""
    for name, by in groups.items():
        def previous_sum(values):
            return _past(values, by).fillna(0).groupby(by, sort=False).cumsum().to_numpy()
        error = previous_sum(answer - baseline)
        info = previous_sum(baseline * (1. - baseline))
        update = error / (info + 1.)
        now[key + "_" + name] = update
        now[key + "_posterior_" + name] = _sigmoid(np.log(baseline / (1.-baseline)) + update)


def mastery(z, raw, now, held, *, edit=None):
    """AS2015. Reconstruct mastery runs and estimates from the preceding log ID.

    The cohort clock is the last completed activity. Earlier students from
    the target fold and the validation fold are excluded from all peer sums.
    """
    u, q, y, folds = (z[k].to_numpy() for k in ("uid", "q", "r", "fold"))
    topic = z.groupby(["uid", "q"], sort=False)
    seen = topic.cumcount()
    success = topic.r.shift().fillna(0).groupby([u, q], sort=False).cumsum()
    prev_q = _past(q, u)
    previous = _past(y, u)
    switches = prev_q.ne(q)
    block = switches.cumsum()
    pos = z.groupby(block, sort=False).cumcount()
    before = previous.where(~switches, 0).groupby(block, sort=False).cumsum()
    last_topic = prev_q.where(switches).groupby(u).ffill().fillna(-1).astype(int)
    now["item_blocks"] = switches.groupby([u, q], sort=False).cumsum()
    now["run_wrong"] = pos - before
    now["run_rate"] = (before+2) / (pos+3)
    now["prior_topic_score"] = previous.where(switches).groupby(u).ffill()
    now["prior_topic_size"] = _past(pos+1, u).where(switches).groupby(u).ffill()
    now["last_topic_prior"] = _prior(now, "transition", q * (int(q.max())+2) + last_topic, y, folds, held, 15.)
    signs = np.zeros(len(z), dtype=np.int64)
    for lag in range(1, 7):
        past = topic.r.shift(lag)
        signs = signs * 3 + past.fillna(2).astype(int).to_numpy()
        now["skill_lag_" + str(lag)] = past
        if lag in (2, 4, 6):
            _prior(now, "transition_" + str(lag), q * 729 + signs, y, folds, held, 15.)
    rate = _prior(now, "strength", (q * 16 + np.minimum(seen, 15)) * 16 +
                  np.minimum(success, 15).astype(int), y, folds, held, 12.)
    _adjust(now, "practice", {"all": u, "topic": [u, q]}, y, rate)

    log = raw.log_id.to_numpy(dtype=np.int64)
    if edit is not None:
        log = log.copy()
        log[edit] += 12345
    prev = _past(log, u).fillna(-1).to_numpy()
    for n in (25, 250):
        now["peers_" + str(n)] = np.zeros(len(z))
    for fold in np.unique(folds):
        fit = (folds != held) & (folds != fold)
        query = folds == fold
        for concept in np.unique(q[query]):
            learn = np.flatnonzero(fit & (q == concept))
            target = query & (q == concept)
            learn = learn[np.argsort(log[learn], kind="stable")]
            end = np.searchsorted(log[learn], prev[target], side="left")
            total = np.r_[0, np.cumsum(y[learn])]
            for n in (25, 250):
                first = np.maximum(end-n, 0)
                now["peers_" + str(n)][target] = (total[end]-total[first]+7) / (end-first+10)
    for n in (3, 12):
        delta = _past(y-rate, u)
        now["recent_adjusted_" + str(n)] = delta.groupby(u, sort=False).ewm(span=n).mean().to_numpy()


def steps(z, raw, groups, now, held, *, edit=None):
    """AL2005. At step start, only past steps already finished can supply totals."""
    u, y, folds = (z[k].to_numpy() for k in ("uid", "r", "fold"))
    effects = {"unit": (groups["unit"], 4.), "kc_set": (groups["combo"], 1.),
               "kind": (groups["kind"], 2.), "family": (groups["family"], 3.),
               "problem": (groups["problem"], 3.), "step": (groups["step"], 1.),
               "question": (z.q, .8), "ability": (u, 1.)}
    parts, ids = _intercepts(y, folds, effects, held)
    now.update({"difficulty_" + k: v for k, v in parts.items()})
    baseline = _sigmoid(.5 + sum(parts.values()))
    now["rasch_prior"] = baseline
    _adjust(now, "rasch", {"all": u, "concept": [u, z.c], "problem": [u, ids["problem"]],
                           "unit": [u, ids["unit"]], "kind": [u, ids["kind"]]}, y, baseline)

    start = pd.to_datetime(raw["Step Start Time"])
    end = pd.to_datetime(raw["Step End Time"])
    first = pd.to_datetime(raw["First Transaction Time"])
    if edit is not None:
        end = end + pd.to_timedelta(edit.astype(int)*3600, unit="s")
        first = first + pd.to_timedelta(edit.astype(int)*3600, unit="s")
    finished = end.groupby(u).shift().le(start)
    now["previous_finished"] = finished
    now["time_since_end"] = (start - end.groupby(u).shift()).dt.total_seconds().where(finished)
    metrics = {"hints": raw["Hints"], "incorrect": raw["Incorrects"],
               "duration": raw["Step Duration (sec)"], "reading": (first-start).dt.total_seconds()}
    for label, values in metrics.items():
        values = np.log1p(values.fillna(0).clip(lower=0))
        if edit is not None:
            values = values + edit * 19.
        prior = values.groupby(u).shift().where(finished)
        now["finished_" + label] = prior
        for kind in ("kc_set", "kind", "problem", "question"):
            _, estimate = _estimate(ids[kind], values.to_numpy(), folds, np.ones(len(z), bool), held, 6.)
            now[kind + "_" + label] = estimate
        gap = (values - estimate).groupby(u).shift().where(finished)
        now[label + "_excess"] = gap
        now[label + "_personal"] = gap.groupby(u, sort=False).expanding().mean().to_numpy()
        now[label + "_recent"] = gap.groupby(u, sort=False).rolling(5, min_periods=1).mean().to_numpy()
    for name in ("kc_set", "kind", "step"):
        codes = ids[name]
        prior = _past(codes, u).fillna(-1).astype(np.int64)
        _prior(now, name + "_previous", codes * (int(codes.max())+2) + prior, y, folds, held)
    # Problem and step names are the same assigned identifiers as in the release.
    step = raw["Step Name"].fillna("")
    for i, pattern in enumerate([r"\d+\.\d+", r"-\d", r"\^", r"\([^)]+\)", r"[a-z]+", r"[A-Z]+", r"\d{2,}"]):
        now["shape_extra_" + str(i)] = step.str.count(pattern)
    for k in ("R", "C"):
        now["grid_" + k] = pd.to_numeric(step.str.extract(k+r"(\d+)", expand=False), errors="coerce")
    for k, value in [("lhs", step.str.partition("=")[0]), ("rhs", step.str.partition("=")[2])]:
        _prior(now, k + "_type", value.str.replace(r"\d+", "#", regex=True), y, folds, held)
    for n in (4, 16, 64):
        lag = _past(y - baseline, u)
        now["personal_" + str(n)] = lag.groupby(u, sort=False).ewm(span=n).mean().to_numpy()
