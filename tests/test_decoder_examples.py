"""B19: the worked three-zone example and the decoder edge cases quoted in the report (plan section 5.6)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import torch
from src.decoder import Decoder

PILES, B = [4.0, 8.0, 6.0], 12


def decode(genes):
    return Decoder(PILES, B).decode(torch.tensor([genes], dtype=torch.float64))[0]


def test_worked_example():
    x = decode([0.85, 0.20, 0.80, 0.50, 0.30]).tolist()
    print("\nworked example ->", x)
    assert x in ([4.0, 5.0, 1.0], [4.0, 4.0, 2.0])             # the tie between zones B and C may go either way
    assert sum(x) == 10 and x[0] == 4.0                         # target floor(0.85 * 12) = 10; zone A is capped at its 4 piles
    assert all(xi <= c for xi, c in zip(x, PILES))
    assert sum(x) + 15 * sum(xi > 0 for xi in x) == 55          # cost = ports + F x zones


def test_same_genome_gives_same_layout():
    g = [0.85, 0.20, 0.80, 0.50, 0.30]
    assert decode(g).tolist() == decode(g).tolist()


def test_all_weights_at_or_below_threshold_give_an_empty_layout():
    for genes in ([1.0, 0.60, 0.50, 0.60, 0.10], [1.0, 0.50, 0.50, 0.50, 0.50]):   # second case: weights equal to the threshold
        assert decode(genes).sum() == 0
