import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from calibration.monotone import select
from certification.dkw_envelopes import envelopes, radius
from certification.optimality_bounds import certify
from empirical_process.conditional import operating

from .io import write


def smoke(out, cfg):
    streams = np.random.SeedSequence(cfg["monte_carlo"]["seed"]).spawn(4)

    def draw(stream, n):
        rng = np.random.default_rng(stream)
        e, g = rng.integers(0, 2, (2, n))
        x = rng.normal(size=(n, 2))
        y = (x[:, 0] + 0.12 * g + 0.1 * e + rng.normal(scale=0.5, size=n) > 0).astype(int)
        return x, y, e, g

    X, y, _, _ = draw(streams[0], 800)
    model = LogisticRegression().fit(X, y)
    X, y, _, _ = draw(streams[1], 400)
    cal, _loss = select(model.predict_proba(X)[:, 1], y, cfg["calibration"])
    X, y, e, g = draw(streams[2], 3000)
    s = cal.predict(model.predict_proba(X)[:, 1])
    grid = np.linspace(0, 1, 21)
    se, sp, n = operating(s, e, g, y, [0, 1], [0, 1], grid)
    status, low, up, gap = certify(
        grid, envelopes(se, sp, radius(n)), {"a": 0.4, "b": 0.4, "delta": 0.45, "penalty": 0.1, "ref": 0.5}
    )
    X, y, e, g = draw(streams[3], 500)
    s = cal.predict(model.predict_proba(X)[:, 1])
    returned = up.indices is not None
    write(
        out / "smoke.json",
        {
            "status": status,
            "lower": low.objective,
            "upper": up.objective,
            "gap": gap,
            "count": n,
            "calibration": cal.family,
            "heldout_ap": average_precision_score(y, s),
            "accuracy": np.mean((s >= grid[np.array(up.indices)][g]) == y) if returned else None,
        },
    )
