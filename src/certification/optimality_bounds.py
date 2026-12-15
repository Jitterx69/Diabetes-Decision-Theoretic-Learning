from decision_optimization.parametric_search import solve

from .inner_feasibility import inner
from .outer_feasibility import outer


def certify(grid, bands, requirements, solver=solve):
    lower = solver(outer(grid, bands, **requirements))
    upper = solver(inner(grid, bands, **requirements))
    if "unresolved" in (lower.status, upper.status):
        status = "solver unresolved"
    elif upper.indices is not None:
        status = "certified feasibility"
    elif lower.indices is None:
        status = "certified incompatibility"
    else:
        status = "statistical indeterminacy"
    gap = None if None in (lower.objective, upper.objective) else upper.objective - lower.objective
    if gap is not None and gap < -1e-7:
        raise ArithmeticError("Reversed optimality bounds")
    return status, lower, upper, gap
