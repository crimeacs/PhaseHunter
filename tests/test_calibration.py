import torch

from phasehunter.calibration import LEVELS, Calibrator, _blur, calibration_scores, cdf_at, quantile


def gaussian(centre, sigma, samples=1000):
    t = torch.arange(samples, dtype=torch.float32)
    return -0.5 * ((t - centre[:, None]) / sigma) ** 2


def simulate(n, stated, actual, miss, seed=0):
    g = torch.Generator().manual_seed(seed)
    truth = 100 + 800 * torch.rand(n, generator=g)
    centre = truth + actual * torch.randn(n, generator=g)
    lost = torch.rand(n, generator=g) < miss
    centre = torch.where(lost, 1000 * torch.rand(n, generator=g), centre).clamp(0, 999)
    return gaussian(centre, stated), truth


def test_overconfident_picker_is_repaired_on_unseen_picks():
    dev, dev_truth = simulate(2000, stated=2, actual=15, miss=0.03)
    test, test_truth = simulate(2000, stated=2, actual=15, miss=0.03, seed=1)
    before = calibration_scores(torch.softmax(test, -1), test_truth)
    after = calibration_scores(Calibrator.fit(dev, dev_truth, steps=80)(test), test_truth)
    assert before["cover68"] < 0.2
    assert abs(after["cover68"] - 0.68) < 0.04
    assert abs(after["cover95"] - 0.95) < 0.02
    assert after["nll"] < before["nll"] and after["crps"] < before["crps"]


def test_underconfident_picker_is_sharpened():
    dev, dev_truth = simulate(2000, stated=40, actual=10, miss=0.0)
    q = Calibrator.fit(dev, dev_truth, steps=80)(dev)
    scores = calibration_scores(q, dev_truth)
    assert abs(scores["cover68"] - 0.68) < 0.04


def test_calibration_returns_a_distribution_even_at_the_edges():
    q = Calibrator(1.0, 30.0, 0.01)(gaussian(torch.tensor([0.0, 999.0]), 2.0))
    assert torch.allclose(q.sum(-1), torch.ones(2), atol=1e-4)


def test_quantiles_of_a_uniform_are_unbiased():
    p = torch.full((1, 1000), 1e-3)
    assert abs(float(quantile(p, 0.5)) - 499.5) < 1


def test_blur_matches_a_direct_convolution():
    p = torch.zeros(1, 400)
    p[0, 150] = 1.0
    expected = torch.softmax(-0.5 * ((torch.arange(400.0) - 150) / 12) ** 2, 0)
    assert torch.allclose(_blur(p, torch.tensor(12.0))[0], expected, atol=1e-5)


def test_cdf_is_the_inverse_of_the_quantile():
    p = torch.softmax(gaussian(torch.tensor([300.3, 611.8]), 4.0), -1)
    for q in (0.03, 0.4, 0.5, 0.97):
        assert torch.allclose(cdf_at(p, quantile(p, q)), torch.full((2,), q), atol=1e-3)


def test_every_interval_holds_on_unseen_picks_when_the_errors_have_another_shape():
    def heavy_tailed(seed):  # errors follow a Laplace law, which no blurred Gaussian matches
        g = torch.Generator().manual_seed(seed)
        truth = 200 + 600 * torch.rand(4000, generator=g)
        u = torch.rand(4000, generator=g) - 0.5
        return gaussian((truth - 12 * u.sign() * torch.log1p(-2 * u.abs())).clamp(0, 999), 3.0), truth

    calibrator = Calibrator.fit(*heavy_tailed(0), steps=80)
    curve, truth = heavy_tailed(1)
    plain = calibration_scores(calibrator(curve), truth)
    exact = calibration_scores(calibrator(curve), truth, reach=calibrator.reach)
    for level in LEVELS:
        assert abs(exact[f"cover{round(100 * level)}"] - level) < 0.025
    assert exact["coverage_error"] < plain["coverage_error"]
    assert exact["mae"] == plain["mae"] and exact["crps"] == plain["crps"]
