import numpy as np
from scipy.stats import beta, binomtest, norm
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score


def div(x, y):
    return x / y if y else np.nan


def metrics(y, s, pred):
    y = np.asarray(y, int)
    pred = np.asarray(pred, bool)
    p = y == 1
    tp, tn, fp, fn = (sum(p & pred), sum(~p & ~pred), sum(~p & pred), sum(p & ~pred))
    se, sp = div(tp, tp + fn), div(tn, tn + fp)
    return {
        "n": len(y),
        "accuracy": div(tp + tn, len(y)),
        "precision": div(tp, tp + fp),
        "sensitivity": se,
        "specificity": sp,
        "f1": div(2 * tp, 2 * tp + fp + fn),
        "balanced_accuracy": (se + sp) / 2,
        "balanced_error": 1 - (se + sp) / 2,
        "mcc": div(
            float(tp) * tn - float(fp) * fn, np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        ),
        "roc_auc": roc_auc_score(y, s) if p.any() and (~p).any() else np.nan,
        "average_precision": average_precision_score(y, s) if p.any() else np.nan,
        "brier": brier_score_loss(y, s),
        "log_loss": log_loss(y, s, labels=[0, 1]),
    }


def cp(k, n, alpha):
    if not n:
        return 0.0, 1.0
    return (
        float(beta.ppf(alpha / 2, k, n - k + 1)) if k else 0.0,
        float(beta.ppf(1 - alpha / 2, k + 1, n - k)) if k < n else 1.0,
    )


def mcnemar(y, a, b):
    ca, cb = np.asarray(a) == y, np.asarray(b) == y
    n10, n01 = int(sum(ca & ~cb)), int(sum(~ca & cb))
    return n10, n01, float(binomtest(n10, n10 + n01).pvalue) if n10 + n01 else 1.0


def delong(y, a, b):
    y = np.asarray(y)

    def placements(s):
        pos, neg = np.asarray(s)[y == 1], np.asarray(s)[y == 0]
        if min(len(pos), len(neg)) < 2:
            raise ValueError("DeLong requires multiple observations in each class")

        def mid(ref, test):
            ref = np.sort(ref)
            return (np.searchsorted(ref, test, "left") + np.searchsorted(ref, test, "right")) / (2 * len(ref))

        return mid(neg, pos), 1 - mid(pos, neg)

    ap, an = placements(a)
    bp, bn = placements(b)
    dp, dn = ap - bp, an - bn
    se = np.sqrt(dp.var(ddof=1) / len(dp) + dn.var(ddof=1) / len(dn))
    diff = dp.mean()
    return float(diff), float(se), float(2 * norm.sf(abs(diff) / se)) if se else (1.0 if diff == 0 else 0.0)


def holm(p):
    p = np.asarray(p)
    order = np.argsort(p)
    result = np.empty_like(p, dtype=float)
    result[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return result


def primary(y, group, proposed, baseline, groups, cfg):
    y, g, a, b = map(np.asarray, (y, group, proposed, baseline))
    bounds = []
    observed = []
    for decision in (a, b):
        ci = []
        est = []
        for h in groups:
            v = decision[(y == 1) & (g == h)]
            ci.append(cp(int(v.sum()), len(v), cfg["sensitivity_budget"] / (2 * len(groups))))
            est.append(v.mean() if len(v) else np.nan)
        bounds.append(np.min(ci, axis=0))
        observed.append(np.min(est))
    dl, du = bounds[0][0] - bounds[1][1], bounds[0][1] - bounds[1][0]
    # D_Sp uses two paired discordance probabilities among recorded negatives.
    a, b = a[y == 0], b[y == 0]
    gain = int(sum((a == 0) & (b == 1)))
    loss = int(sum((a == 1) & (b == 0)))
    l1, u1 = cp(gain, len(a), cfg["specificity_budget"] / 2)
    l2, u2 = cp(loss, len(a), cfg["specificity_budget"] / 2)
    sl, su = l1 - u2, u1 - l2
    d = observed[0] - observed[1]
    return {
        "D_Se": d,
        "D_Se_lower": dl,
        "D_Se_upper": du,
        "D_Sp": div(gain - loss, len(a)),
        "D_Sp_lower": sl,
        "D_Sp_upper": su,
        "meets_endpoint": bool(
            dl > 0 and d >= cfg["effect_target"] and sl > -cfg["equivalence"] and su < cfg["equivalence"]
        ),
    }
