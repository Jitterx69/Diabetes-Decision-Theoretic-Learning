from decision_optimization.problem import make_problem


def inner(grid, bands, **requirements):
    return make_problem(grid, bands, **requirements)
