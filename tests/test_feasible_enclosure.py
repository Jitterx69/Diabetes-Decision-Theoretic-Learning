from decision_optimization.problem import enumerate_policies


def test_set_inclusions(fixture):
    sets = [{k for k, v, gap in enumerate_policies(p) if gap <= 1e-10} for p in fixture]
    assert sets[1] < sets[0] < sets[2]
    assert [len(x) for x in sets] == [37, 12, 47]
