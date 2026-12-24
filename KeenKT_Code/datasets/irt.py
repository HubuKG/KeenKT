"""Optional cross-fitted Rasch and past-behaviour features for AS2009.

All teacher/class/item tables exclude the held students. On a training row
the entire student's fold is excluded as well. Post-interaction observations
may influence the same student's next prediction only after an explicit lag.
"""
import numpy as np
import pandas as pd

from .context import _estimate


def _sigmoid(values):
    return 1. / (1. + np.exp(-np.clip(values, -35., 35.)))


def _intercepts(labels, folds, groups, held, student_key="ability"):
    """Regularized logistic fixed effects fitted by diagonal Newton steps.

    The student effect is a nuisance variable for training. It is never
    looked up or exported for a target student.
    """
    codes = {k: pd.factorize(v, use_na_sentinel=False)[0] for k, (v, _) in groups.items()}
    result = {k: np.zeros(len(labels)) for k in groups if k != student_key}
    for fold in np.unique(folds):
        fit = (folds != held) & (folds != fold)
        target = folds == fold
        if not fit.any():
            raise ValueError("Rasch priors require at least two training folds")
        z = np.full(fit.sum(), .5)
        params = {k: np.zeros(int(v.max()) + 1) for k, v in codes.items()}
        indices = {k: v[fit] for k, v in codes.items()}
        response = labels[fit]
        for _ in range(7):
            for name, index in indices.items():
                scale = groups[name][1]
                param = params[name]
                p = _sigmoid(z)
                score = np.bincount(index, weights=response-p, minlength=len(param)) - scale*param
                info = np.bincount(index, weights=p*(1-p), minlength=len(param)) + scale
                delta = (score / info).clip(-2, 2)
                z += delta[index]
                param += delta
        for k in result:
            result[k][target] = params[k][codes[k][target]]
    return result, codes


def enrich(z, held, fields, now, completed):
    """Add item priors, online ability residuals and conditional response history."""
    students, response, folds = (z[col].to_numpy() for col in ("uid", "r", "fold"))
    groups = {"concept": (z.c, 4.), "school": (fields["school_id"], 15.),
              "class": (fields["student_class_id"], 12.), "assignment": (fields["assignment_id"], 8.),
              "template": (fields["template_id"], 1.5), "task": (z.q, .8), "ability": (students, 1.)}
    parts, codes = _intercepts(response, folds, groups, held)
    log_odds = np.zeros(len(response))
    for k, values in parts.items():
        now["irt_" + k] = values
        log_odds += values
    baseline = _sigmoid(log_odds + .5)
    now["pred"] = baseline
    now["rasch_gap"] = pd.Series(baseline).groupby(students).diff()
    err = pd.Series(response - baseline)
    info = pd.Series(baseline * (1-baseline))
    for name, group in [("student", students), ("template", [students, fields["template_id"]]),
                        ("concept", [students, z.c]), ("kind", [students, fields["answer_type"]]),
                        ("assignment", [students, fields["assignment_id"]])]:
        def before(x):
            return x.groupby(group).shift().fillna(0).groupby(group).cumsum().to_numpy()
        adj = before(err) / (before(info) + 1)
        now[name + "_adjustment"] = adj
        now[name + "_rasch"] = _sigmoid(log_odds + .5 + adj)

    all_rows = np.ones(len(folds), dtype=bool)
    for key in ["ms_first_response", "attempt_count", "hint_count", "first_action"]:
        x = np.asarray(completed[key])
        for grp in ["task", "template", "assignment"]:
            _, est = _estimate(codes[grp], x, folds, all_rows, held)
            now[grp + "_" + key] = est
            if grp == "task":
                error = pd.Series(x - est).groupby(students, sort=False).shift()
                by_student = error.groupby(students, sort=False)
                now[key + "_personal"] = by_student.expanding().mean().to_numpy()
                now[key + "_surprise"] = error
                now[key + "_surprise_recent"] = by_student.rolling(5, min_periods=1).mean().to_numpy()
    for key in ["task", "concept", "template", "assignment"]:
        idx = z.c if key == "concept" else codes[key]
        lag = pd.Series(idx).groupby(students).shift().fillna(-1).astype(int)
        joint = pd.factorize(idx.astype("int64") * (int(idx.max())+2) + lag)[0]
        cnt, est = _estimate(joint, response, folds, all_rows, held, 5.)
        now[key + "_given_previous"] = est
        now[key + "_transition_count"] = cnt
    return fields, now, completed
