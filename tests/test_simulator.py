"""E1: simulator tests. Synthetic data only, so they run in seconds and need no dataset."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np, pytest, torch
import config as cfg
from src import simulator as sim

DT = torch.float64


def mk(L, cap, A):
    return sim.prepare(L, cap, A, "cpu", DT)


def random_world(seed, Z=40, S=6, scale=1.6):
    r = np.random.default_rng(seed)
    cap = r.integers(4, 40, Z).astype(float)
    A = (r.random((Z, Z)) < 0.12).astype(float); A = np.triu(A, 1); A = A + A.T      # symmetric, no self-loops
    L = r.random((S, 24, Z)) * cap * scale
    return mk(L, cap, A)


def test_toy_hub_does_not_reuse_spare():
    """Three leaves are each 10 short; the hub has 10 spare. The old rule absorbed 30. Correct unmet = 20."""
    A = np.array([[0, 1, 1, 1], [1, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0]], float)
    cap = np.array([20., 10, 10, 10]); L = np.zeros((1, 24, 4)); L[0, 0] = [10, 20, 20, 20]
    Lt, ct, At = mk(L, cap, A)
    u = sim.simulate(np.zeros(4), Lt, ct, At, sigma=1.0, rounds=3)
    assert abs(float(u[0]) - 20.0) < 1e-9


def test_sigma_loses_share_immediately():
    A = np.array([[0, 1], [1, 0]], float)
    Lt, ct, At = mk(np.array([[[30., 0.]] * 24]), np.array([10., 100.]), A)
    u = sim.simulate(np.zeros(2), Lt, ct, At, sigma=0.8, rounds=3)
    assert abs(float(u[0]) - 24 * 20 * 0.2) < 1e-9          # overflow 20/hour, 20% lost, 80% absorbed by spare


def test_no_destination_exceeds_spare_and_flows_balance():
    Lt, ct, At = random_world(1)
    x = torch.zeros(Lt.shape[-1], dtype=DT)
    _, d = sim.simulate(x, Lt, ct, At, detail=True)
    assert (d["absorbed_in"] <= d["spare0"] + 1e-9).all()                       # spare never reused
    assert (d["moved_out"] <= cfg.SPILL_SHARE * d["overflow"] + 1e-9).all()      # only willing demand moves
    assert torch.allclose(d["absorbed_in"].sum(-1), d["moved_out"].sum(-1), atol=1e-8)   # what leaves arrives


def test_served_never_exceeds_demand():
    Lt, ct, At = random_world(2)
    x = torch.zeros(Lt.shape[-1], dtype=DT)
    u, d = sim.simulate(x, Lt, ct, At, detail=True)
    total = Lt.sum(dim=(-1, -2))
    assert (u >= -1e-9).all()
    served_all = d["served"].sum(dim=(-1, -2)) + d["absorbed_in"].sum(dim=(-1, -2))
    assert (served_all <= total + 1e-8).all()
    assert torch.allclose(served_all + u, total, atol=1e-8)                      # demand = served + unmet


def test_isolated_zone_gets_no_spill():
    A = np.array([[0, 0, 0], [0, 0, 1], [0, 1, 0]], float)                       # zone 0 has no neighbours
    cap = np.array([5., 50, 50]); L = np.zeros((1, 24, 3)); L[0, :, 0] = 9.0
    Lt, ct, At = mk(L, cap, A)
    u = sim.simulate(np.zeros(3), Lt, ct, At, sigma=1.0)
    assert abs(float(u[0]) - 24 * 4.0) < 1e-9


def test_more_ports_never_raise_unmet():
    bad = 0
    r = np.random.default_rng(5)
    for s in range(30):
        Lt, ct, At = random_world(100 + s)
        Z = Lt.shape[-1]
        x = torch.zeros(Z, dtype=DT); x[r.choice(Z, 8, replace=False)] = torch.as_tensor(r.integers(0, 6, 8), dtype=DT)
        for _ in range(10):
            y = x.clone(); z = int(r.integers(Z)); y[z] += float(r.integers(1, 6))
            if (sim.simulate(y, Lt, ct, At) > sim.simulate(x, Lt, ct, At) + 1e-9).any():
                bad += 1
    assert bad == 0


def test_reproducible():
    Lt, ct, At = random_world(7)
    x = torch.arange(Lt.shape[-1], dtype=DT) % 3
    assert torch.equal(sim.simulate(x, Lt, ct, At), sim.simulate(x, Lt, ct, At))


def test_batch_equals_loop():
    Lt, ct, At = random_world(8)
    Z = Lt.shape[-1]
    X = torch.as_tensor(np.random.default_rng(0).integers(0, 5, (7, Z)), dtype=DT)
    b = sim.simulate(X, Lt, ct, At, chunk=3)
    loop = torch.stack([sim.simulate(X[i], Lt, ct, At) for i in range(7)])
    assert torch.allclose(b, loop, atol=1e-9)


def test_objectives_shape_cvar_cost():
    Lt, ct, At = random_world(9, S=20)
    Z = Lt.shape[-1]
    x = torch.zeros(2, Z, dtype=DT); x[1, :5] = 3.0
    F = sim.objectives(x, Lt, ct, At, cfg)
    assert F.shape == (2, 3)
    assert (F[:, 1] >= F[:, 0] - 1e-9).all()                                      # CVaR >= mean
    assert float(F[0, 2]) == 0.0 and float(F[1, 2]) == 15.0 + cfg.FIXED_COST * 5  # cost = ports + F * zones


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")
def test_gpu_equals_cpu():
    Lt, ct, At = random_world(10)
    Z = Lt.shape[-1]
    x = torch.as_tensor(np.random.default_rng(1).integers(0, 5, (4, Z)), dtype=DT)
    cpu = sim.simulate(x, Lt, ct, At)
    g = sim.prepare(Lt.cpu().numpy(), ct.cpu().numpy(), At.cpu().numpy(), "cuda", torch.float32)
    gpu = sim.simulate(x, *g).cpu().double()
    assert torch.allclose(cpu, gpu, rtol=1e-4, atol=1e-3)
