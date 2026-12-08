"""Testet e vlerësuesit tonë (src/evaluate.py) në raste të vogla, të njohura."""
import pytest

from evaluate import N_STACIONE, build_x, evaluate, is_valid

# 12 dritare me gjatësi 5 ditë dhe hendek 1.5 ditë
DRITARET = [[6.5 * i, 6.5 * i + 5] for i in range(N_STACIONE)]


def test_pa_asteroide():
    r = evaluate(build_x(DRITARET, {}))
    assert r == [0, 0, 0, -0.5, 0] and is_valid(r)


def test_asteroid_jashte_dritares():
    # Asteroidi 1 mbërrin te stacioni 1 në ditën 73.28, por dritarja është [0, 5]
    r = evaluate(build_x(DRITARET, {1: (1, 1)}))
    assert r[4] == 1 and not is_valid(r)


@pytest.mark.parametrize("mundesia", [0, 99])
def test_mundesi_e_pavlefshme(mundesia):
    r = evaluate(build_x(DRITARET, {1: (1, mundesia)}))
    assert r[2] == 1 and not is_valid(r)


def test_asteroid_i_perseritur():
    x = build_x(DRITARET, {})
    x[2 * N_STACIONE + 3] = 1          # asteroidi 2 zëvendësohet me 1
    r = evaluate(x)
    assert r[1] == 2 and not is_valid(r)


def test_hendek_saktesisht_1_dite_lejohet():
    # ESA: "të paktën një ditë", pra ineq1 = 0 është e vlefshme
    d = [list(p) for p in DRITARET]
    d[1][0] = 6.0
    r = evaluate(build_x(d, {}))
    assert r[3] == 0 and is_valid(r)


def test_hendek_me_pak_se_1_dite_s_lejohet():
    d = [list(p) for p in DRITARET]
    d[1][0] = 5.5
    r = evaluate(build_x(d, {}))
    assert r[3] == pytest.approx(0.5) and not is_valid(r)


def test_gjatesia_e_x():
    assert len(build_x(DRITARET, {})) == 1044
    with pytest.raises(ValueError):
        evaluate([0.0] * 10)
