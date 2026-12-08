"""Krahason vlerësuesin tonë (evaluate.py) me kodin zyrtar të ESA-s (esa_udp.py).

Kontrollon 200 zgjidhje të rastit dhe TË GJITHA zgjidhjet e ruajtura te
solutions/*.json: për secilën, M_min jonë dhe e ESA-s duhet të përputhen, dhe
zgjidhja duhet të jetë e vlefshme te të dy vlerësuesit dhe brenda kufijve të ESA-s.

Ekzekutimi, nga rrënja e projektit:  python src/check_evaluate.py
(esa_udp.py e kërkon databazën te ./data/spoc/scheduling/candidates.txt)
"""
import json
import random
import sys
from pathlib import Path

from esa_udp import udp
from evaluate import build_x, evaluate, is_valid
from random_search import random_assignment, random_windows

RRENJA = Path(__file__).resolve().parent.parent
N_RASTIT = 200
TOLERANCA = 1e-4  # ESA llogarit me float32, ne me float64


def krahaso(x):
    """Kthen (a përputhet M_min, a është e vlefshme te ne, te ESA, M_min jonë)."""
    yni = evaluate(x)
    # ESA kthen (fitness, eq1, eq2, ineq1, ineq2), me fitness = -M_min
    esa = udp.fitness(x)
    masa_njelloj = abs(yni[0] - (-esa[0])) <= TOLERANCA
    # Të njëjtat kushte vlefshmërie, të zbatuara mbi numrat e ESA-s
    return masa_njelloj, is_valid(yni), is_valid(esa), yni[0]


def main():
    # 200 zgjidhje të rastit + të gjitha zgjidhjet e ruajtura
    rng = random.Random(0)
    zgjidhjet = []
    for i in range(N_RASTIT):
        dritaret = random_windows(rng)
        x = build_x(dritaret, random_assignment(dritaret, rng))
        zgjidhjet.append((f"e rastit {i}", x))
    for rruga in sorted((RRENJA / "solutions").glob("*.json")):
        with open(rruga, encoding="utf-8") as f:
            zgjidhjet.append((rruga.name, json.load(f)["x"]))
    lb, ub = udp.get_bounds()

    masa_ok = vlefshme_yni = vlefshme_esa = te_gjitha_ok = jo_zero = 0
    for emri, x in zgjidhjet:
        masa_njelloj, v_yni, v_esa, m_min = krahaso(x)
        masa_ok += masa_njelloj
        vlefshme_yni += v_yni
        vlefshme_esa += v_esa
        jo_zero += m_min > 0
        # Kufijtë e ESA-s kontrollohen vetëm te zgjidhjet e ruajtura: ato të rastit
        # janë vetëm për të krahasuar dy vlerësuesit
        brenda = not emri.endswith(".json") or all(p <= v <= l for p, v, l in zip(lb, x, ub))
        ok = masa_njelloj and v_yni and v_esa and brenda
        te_gjitha_ok += ok
        if emri.endswith(".json") or not ok:
            print(f"{emri:28s} M_min jonë = {m_min:.6f}, ESA = {-udp.fitness(x)[0]:.6f}, "
                  f"e vlefshme te ne: {v_yni}, te ESA: {v_esa}, brenda kufijve: {brenda}")

    n = len(zgjidhjet)
    print(f"M_min përputhet:       {masa_ok}/{n}")
    print(f"E vlefshme te ne:      {vlefshme_yni}/{n}")
    print(f"E vlefshme te ESA:     {vlefshme_esa}/{n}")
    print(f"Përputhen plotësisht:  {te_gjitha_ok}/{n}")
    print(f"(me M_min > 0:         {jo_zero}/{n})")
    if te_gjitha_ok != n:
        sys.exit(1)  # gabim, që të mos kalojë pa u vënë re


if __name__ == "__main__":
    main()
