"""Transfer from prior untagged steps in AL2005 or related topics in AS2015."""
import numpy as np
import pandas as pd


def add_untagged(raw, ids, z, now, edit=None):
    """Keep exactly the original scoring set. Extra steps supply history only."""
    d = raw.dropna(subset=["Anon Student Id", "First Transaction Time"]).copy()
    d = d[d["Correct First Attempt"].isin([0, 1])].copy()
    d["uid"] = d["Anon Student Id"].astype(str).map(ids["uid"])
    d["rank"] = d.uid.map(dict(zip(z.uid.unique(), range(z.uid.nunique()))))
    d = d.dropna(subset=["rank"]).sort_values(["rank", "First Transaction Time"], kind="stable")
    d = d.reset_index(drop=True)
    ok = d["KC(Default)"].notna()
    names = (d["Problem Name"] + "----" + d["Step Name"]).str.replace("_", "####", regex=False)
    names = names.str.replace(",", "@@@@", regex=False)
    if (not np.array_equal(d.loc[ok, "uid"], z.uid)
            or not np.array_equal(names.loc[ok].map(ids["questions"]), z.q)):
        raise ValueError("Task or student order differs from the unfiltered activity stream")
    if edit is not None:
        mask = np.zeros(len(d), dtype=bool)
        mask[ok] = edit
        mask = pd.Series(mask).groupby(d.uid).cummax()
        d.loc[mask, "Correct First Attempt"] = 1 - d.loc[mask, "Correct First Attempt"]
        for k in ("Hints", "Incorrects", "Step Duration (sec)"):
            d.loc[mask, k] += 100

    def add(name, values):
        now["all_" + name] = np.asarray(values)[ok]

    u = d.uid
    by = d.groupby("uid", sort=False)
    prev = by["Correct First Attempt"].shift()
    complete = pd.to_datetime(by["Step End Time"].shift()) <= pd.to_datetime(d["Step Start Time"])
    observed = prev.where(complete)
    same = d["Problem Name"].eq(by["Problem Name"].shift())
    extra = (~ok).groupby(u).shift(fill_value=False)
    add("same", same)
    add("position", by.cumcount())
    add("step", d.groupby((~same).cumsum(), sort=False).cumcount())
    add("extra", extra)
    add("last", observed)
    add("untagged_prior", observed.where(extra).groupby(u).ffill())
    for k in ("Hints", "Incorrects", "Step Duration (sec)"):
        values = by[k].shift().where(complete)
        add(k, values)
        add(k + "_mean", values.groupby(u, sort=False).rolling(5, min_periods=1).mean())
    for group, name in [(u, "learner"), ([u, d["Problem Name"]], "problem"), ([u, d["Step Name"]], "step")]:
        part = d.groupby(group, sort=False)
        count = part.cumcount()
        hits = part["Correct First Attempt"].shift().fillna(0).groupby(group).cumsum()
        add(name + "_right", hits)
        add(name + "_wrong", count - hits)
        add(name + "_probability", (hits+3) / (count+4))
        add(name + "_previous", part["Correct First Attempt"].shift())
    for width in (3, 10, 50):
        add("avg" + str(width), prev.groupby(u, sort=False).rolling(width, min_periods=1).mean())


def add_transfer(z, now, held):
    """Infer topic relations on other students. Apply them to a strictly lagged prefix."""
    user, q, y, folds = (z[k].to_numpy() for k in ("uid", "q", "r", "fold"))
    # Preserve first-appearance order. The released split shuffles student IDs.
    iu, users = pd.factorize(user, sort=False)
    nc = int(q.max()) + 1
    at = np.r_[0, np.flatnonzero(np.diff(iu)) + 1, len(q)]
    if len(at) != len(users) + 1 or not np.array_equal(iu[at[:-1]], np.arange(len(users))):
        raise ValueError("Expected a contiguous history per student")
    who = folds[at[:-1]]
    if not np.array_equal(who[iu], folds):
        raise ValueError("Student occurs in multiple folds")
    counts = np.zeros((len(users), nc))
    right = np.zeros_like(counts)
    np.add.at(counts, (iu, q), 1)
    np.add.at(right, (iu, q), y)
    features = np.zeros((len(y), 8), dtype=np.float32)
    for fold in np.unique(folds):
        fit = (who != held) & (who != fold)
        if not fit.any():
            raise ValueError("Need two or more training folds to estimate topic relations")
        prior = (right[fit].sum(0)+3) / (counts[fit].sum(0)+4)
        residual = (right[fit]-counts[fit]*prior) / (counts[fit]+2)
        weight = residual.T @ residual
        sd = np.sqrt(np.diag(weight)+.2)
        similarity = weight / np.outer(sd, sd)
        np.fill_diagonal(similarity, 0.)
        projection = np.linalg.solve(weight+np.eye(nc)*2, weight)
        np.fill_diagonal(projection, 0.)
        for j in np.flatnonzero(who == fold):
            start, end = at[j], at[j+1]
            items = q[start:end]
            pos = np.arange(len(items))
            v = np.zeros((len(items), nc))
            n = np.zeros_like(v)
            v[pos, items] = y[start:end] - prior[items]
            n[pos, items] = 1
            v = np.vstack([np.zeros((1, nc)), v[:-1]]).cumsum(0)
            n = np.vstack([np.zeros((1, nc)), n[:-1]]).cumsum(0)
            delta = v / (n+2)
            for a, matrix in enumerate([similarity, projection]):
                w = matrix[items]
                features[start:end, 4*a] = (delta*w).sum(1)
                features[start:end, 4*a+1] = (v*w).sum(1) / (np.abs(w*n).sum(1)+.1)
                features[start:end, 4*a+2] = (np.abs(w)*(n>0)).sum(1)
                features[start:end, 4*a+3] = (w*delta).max(1)
    for i, column in enumerate(features.T):
        now["transfer_" + str(i)] = column
