from decision_optimization.problem import make_problem


def outer(grid, bands, **requirements):
    return make_problem(grid, bands, outer=True, **requirements)
