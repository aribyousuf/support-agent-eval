from supportevals.cost.cascade import calibrate
from supportevals.judges.spec import Verdict


def v(passed, p_pass):
    return Verdict("i", passed, "", p_pass)


def test_threshold_found_when_confidence_separates_agreement():
    proxy = [v(True, 0.99), v(True, 0.95), v(False, 0.05), v(True, 0.55), v(False, 0.45)]
    oracle = [v(True, None), v(True, None), v(False, None), v(False, None), v(True, None)]
    cal = calibrate(proxy, oracle, target=0.95)
    assert cal.threshold == 0.95 and cal.coverage == 0.6


def test_no_threshold_routes_everything_to_oracle():
    proxy = [v(True, 0.99), v(True, 0.98)]
    oracle = [v(False, None), v(False, None)]
    assert calibrate(proxy, oracle, target=0.95).threshold is None
