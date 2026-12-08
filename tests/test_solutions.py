"""Çdo zgjidhje e ruajtur te solutions/ kontrollohet me kodin zyrtar të ESA-s."""
import json
from pathlib import Path

import pytest

from esa_udp import udp
from evaluate import evaluate, is_valid

SKEDARET = sorted((Path(__file__).resolve().parent.parent / "solutions").glob("*.json"))


@pytest.mark.parametrize("rruga", SKEDARET, ids=[p.name for p in SKEDARET])
def test_zgjidhja_eshte_e_vlefshme_te_esa(rruga):
    x = json.load(open(rruga, encoding="utf-8"))["x"]
    yni, esa = evaluate(x), udp.fitness(x)
    lb, ub = udp.get_bounds()
    assert is_valid(esa), f"ESA: {esa}"
    assert is_valid(yni), f"ne: {yni}"
    assert all(p <= v <= l for p, v, l in zip(lb, x, ub)), "jashtë kufijve të ESA-s"
    assert yni[0] == pytest.approx(-float(esa[0]), abs=1e-4)   # ESA llogarit me float32


def test_zgjidhja_me_e_mire_eshte_9_592():
    x = json.load(open(SKEDARET[0].parent / "sa_global.json", encoding="utf-8"))["x"]
    assert -float(udp.fitness(x)[0]) == pytest.approx(9.592187, abs=1e-5)
