"""E1: decoder tests (budget, caps, sparsity, water-filling, seed round trip). Synthetic data, runs in seconds."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np, torch
from src.decoder import Decoder

rng = np.random.default_rng(0)
PILES = rng.integers(4, 60, 275).astype(float)
B = int(0.10 * PILES.sum())


def dec():
    return Decoder(PILES, B)


def random_genomes(P, seed):
    return torch.as_tensor(np.random.default_rng(seed).random((P, 277)), dtype=torch.float64)


def test_budget_and_caps_hold_for_any_genome():
    d = dec()
    for seed in range(20):
        G = random_genomes(200, seed)
        G[::7, 1] = 0.0                      # no threshold: dense layouts
        G[::5, 0] = 1.0                      # spend everything
        x = d.decode(G)
        assert (x.sum(1) <= B + 1e-9).all()
        assert (x <= d.cap[None] + 1e-9).all() and (x >= 0).all()
        assert torch.equal(x, torch.round(x))                         # whole ports


def test_zero_spend_and_threshold_one_give_no_ports():
    d = dec()
    G = random_genomes(10, 1)
    G[:, 0] = 0.0
    assert d.decode(G).sum() == 0
    G = random_genomes(10, 2)
    G[:, 1] = 1.0
    assert d.decode(G).sum() == 0


def test_full_spend_hits_the_budget_exactly_when_feasible():
    d = dec()
    G = random_genomes(50, 3)
    G[:, 0] = 1.0
    G[:, 1] = 0.0
    G[:, 2:] += 1e-3                         # all weights positive
    assert (d.decode(G).sum(1) == B).all()


def test_water_filling_passes_excess_to_other_zones():
    d = Decoder(np.array([2., 10, 10]), budget=10, cap_mult=1.0)       # caps 2, 10, 10
    G = torch.tensor([[1.0, 0.0, 1000.0 / 1000, 0.001, 0.001]], dtype=torch.float64)
    x = d.decode(G)[0]
    assert x.tolist() == [2.0, 4.0, 4.0]


def test_threshold_switches_zones_off():
    d = dec()
    G = random_genomes(100, 4)
    G[:, 0] = 1.0
    G[:, 1] = 0.9
    x = d.decode(G)
    assert ((x > 0).sum(1) <= (G[:, 2:] > 0.9).sum(1)).all()          # only zones above tau can receive ports
    assert ((x > 0).sum(1) < 275).all()


def test_deterministic():
    d = dec()
    G = random_genomes(30, 5)
    assert torch.equal(d.decode(G), d.decode(G.clone()))


def test_encode_decode_round_trip_for_seed_layouts():
    d = dec()
    r = np.random.default_rng(6)
    X = np.zeros((40, 275))
    for i in range(40):
        z = r.choice(275, r.integers(1, 120), replace=False)
        X[i, z] = np.minimum(r.integers(1, 30, len(z)), np.floor(PILES[z]))
        while X[i].sum() > B:                                          # keep within budget
            j = int(np.argmax(X[i])); X[i, j] = max(0, X[i, j] - 5)
    back = d.decode(d.encode(torch.as_tensor(X)))
    assert torch.equal(back, torch.as_tensor(X)), "encode/decode must reproduce greedy seeds exactly"


def test_batch_equals_single():
    d = dec()
    G = random_genomes(12, 7)
    b = d.decode(G)
    for i in range(12):
        assert torch.equal(b[i], d.decode(G[i])[0])
