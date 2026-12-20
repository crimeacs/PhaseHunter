import math

import pytest
import torch

from phasehunter.net import PhaseHunterNet, onset_loss


@pytest.fixture(scope="module")
def net():
    torch.manual_seed(0)
    return PhaseHunterNet(widths=(8, 12, 16, 24, 32), depth=1, attention=1).eval()


@pytest.mark.parametrize("samples", [1000, 3000, 3001, 6000])
def test_output_is_a_distribution_for_any_length(net, samples):
    logp = net(torch.randn(2, 3, samples))
    assert logp.shape == (2, 2, samples + 1)
    assert torch.allclose(logp.exp().sum(-1), torch.ones(2, 2), atol=1e-4)


def test_channel_offsets_and_gain_do_not_change_the_pick(net):
    x = torch.randn(2, 3, 3000)
    shifted = 1e-6 * (x + torch.tensor([5.0, 0.0, -5.0])[None, :, None])
    assert torch.allclose(net(x), net(shifted), atol=1e-2)


def test_flat_window_gives_finite_output(net):
    assert torch.isfinite(net(torch.zeros(1, 3, 3000))).all()


def test_loss_prefers_the_right_sample_and_no_onset():
    logits = torch.zeros(1, 2, 1001)
    logits[0, 0, 400] = 20.0
    logits[0, 1, -1] = 20.0
    logp = logits.log_softmax(-1)
    right = onset_loss(logp, torch.tensor([[400.0, math.nan]]))
    wrong = onset_loss(logp, torch.tensor([[700.0, 300.0]]))
    assert right < wrong


def test_masked_labels_do_not_contribute():
    logp = torch.randn(4, 2, 501).log_softmax(-1)
    onset = torch.tensor([[100.0, math.nan]] * 4)
    mask = torch.tensor([[True, False]] * 4)
    other = onset.clone()
    other[:, 1] = 50.0
    assert torch.equal(onset_loss(logp, onset, mask), onset_loss(logp, other, mask))


def test_net_learns_an_onset_wherever_it_sits():
    torch.manual_seed(1)
    net = PhaseHunterNet(widths=(8, 12, 16, 24, 32), depth=1, attention=1, dropout=0.0)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3)

    def batch(n):
        x, onset = 0.1 * torch.randn(n, 3, 1000), torch.randint(50, 950, (n, 2)).float()
        onset[:, 1] = math.nan
        for i in range(n):
            k = int(onset[i, 0])
            x[i, :, k:] += torch.randn(3, 1000 - k)
        return x, onset

    for _ in range(150):
        x, onset = batch(16)
        loss = onset_loss(net(x), onset)
        opt.zero_grad()
        loss.backward()
        opt.step()
    x, onset = batch(64)
    picks = net.eval().pick(x)
    assert (picks.time[:, 0] - onset[:, 0] / 100).abs().median() < 0.1
    assert (picks.probability[:, 0] > 0.5).float().mean() > 0.9
    assert (picks.probability[:, 1] < 0.5).float().mean() > 0.9
