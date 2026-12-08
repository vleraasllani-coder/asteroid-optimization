"""Large Neighbourhood Search (LNS): MILP i përbashkët, i përsëritur rreth zgjidhjes më të mirë.

Çfarë bën:
    Përmirëson hap pas hapi zgjidhjen më të mirë. Në çdo hap, MILP i
    përbashkët rizgjedh kufijtë e dritareve dhe asteroidet në një "fqinjësi
    të madhe" përreth zgjidhjes aktuale.

Si funksionon:
    1. Nis nga skedari i nisjes (--nisja) ose nga skedari i daljes (--dalja),
       cilido ka M_min më të madh. Parazgjedhja: milp_i_perbashket.json dhe
       lns.json. Për rrugën përfundimtare, nisja është sa_global_milp.json
       (SA global + MILP) dhe dalja sa_global.json.
    2. Në çdo hap zgjedh rastësisht një rreze R nga 0.5, 1, 1.5 ose 2 ditë.
    3. Kufijtë aktualë (mesi i pushimit mes dy dritareve fqinje) janë qendra.
       Çdo kufi mund të lëvizë deri në R ditë. Rendi i stacioneve nuk ndryshon.
    4. MILP i përbashkët zgjidh modelin. Nis nga caktimi aktual (nisje e
       ngrohtë), prandaj nuk del kurrë më keq.
    5. Nëse zgjidhja e re është e vlefshme edhe te ESA dhe ka M_min më të
       madh, ruhet te skedari i daljes dhe hapi tjetër nis prej saj.

Rezultati:
    1. Nga MILP-ja e përbashkët (9.522), me rendin e vjetër të stacioneve:
       M_min = 9.524454 (solutions/lns.json).
    2. Nga SA global + MILP (9.575032, solutions/sa_global_milp.json), me rendin
       [2, 3, 9, 4, 10, 11, 7, 6, 1, 8, 12, 5]: M_min = 9.591006 pas 20 minutash
       (--seed 1) dhe 9.592188 pas rreth 2 orësh gjithsej (vazhduar me --seed 2).
       E vlefshme edhe te ESA; kjo është zgjidhja përfundimtare,
       solutions/sa_global.json.

Pse e përdorëm:
    Rrezja e vogël (0.5) e zgjidh modelin shpejt, por sheh pak. Rrezja e
    madhe (2) sheh më larg, por modeli është më i rëndë. Kur i ndërrojmë
    rastësisht, marrim të dyja: hapa të shpejtë dhe ndonjëherë kërcime më larg.

Si ekzekutohet, nga rrënja e projektit (esa_udp.py e kërkon databazën te
./data/spoc/scheduling/candidates.txt):

    python src/lns.py --hapa 20 --minuta 15 --seed 0   # kërkimi (zgjat orë)
    python src/lns.py --verifiko                       # kontrollon solutions/lns.json

    # rruga përfundimtare: nga SA global + MILP te zgjidhja 9.592
    python src/lns.py --nisja solutions/sa_global_milp.json --dalja solutions/sa_global.json --minuta 10 --hapa 30 --seed 1
    python src/lns.py --nisja solutions/sa_global_milp.json --dalja solutions/sa_global.json --minuta 10 --hapa 12 --seed 2
"""
import argparse
import json
import random
import time
from pathlib import Path

from evaluate import evaluate, load_data
from ils import kontrollo
from milp_i_perbashket import (lexo_nisjen, nga_x, ruaj, verifiko,
                               zgjidh_modelin)

RRENJA = Path(__file__).resolve().parent.parent
RRUGA = RRENJA / "solutions" / "lns.json"
NISJA = RRENJA / "solutions" / "milp_i_perbashket.json"
RREZET = [0.5, 1.0, 1.5, 2.0]  # sa ditë mund të lëvizë çdo kufi në një hap
SAKTESIA = 1e-9                # përmirësim më i vogël se ky nuk llogaritet


def m_min_i_ruajtur(rruga):
    """M_min i skedarit, ose None nëse skedari nuk ekziston.

    E llogarisim vetë nga x. Fusha "M_min" mund të jetë nga ESA (float32),
    dhe atëherë ndryshimi i rrumbullakimit do të dukej si përmirësim.
    """
    if not rruga.exists():
        return None
    with open(rruga, encoding="utf-8") as f:
        return evaluate(json.load(f)["x"])[0]


def lns(hapa, minuta, seed, nisja=NISJA, dalja=RRUGA):
    """Bën "hapa" hapa LNS. Çdo përmirësim ruhet menjëherë te skedari "dalja"."""
    rng = random.Random(seed)

    # Nisja: më e mira mes skedarit të nisjes dhe skedarit të daljes
    burimi = nisja
    m_lns = m_min_i_ruajtur(dalja)
    if m_lns is not None and m_lns > m_min_i_ruajtur(nisja):
        burimi = dalja
    rendi, kufijte, caktimet = lexo_nisjen(burimi)
    m = m_min_i_ruajtur(burimi)
    print(f"Nisja nga {burimi.name}: M_min = {m:.6f}", flush=True)

    fillimi = time.monotonic()
    for hapi in range(1, hapa + 1):
        rrezja = rng.choice(RREZET)
        print(f"\nHapi {hapi}/{hapa}: R = {rrezja}", flush=True)
        rezultati = zgjidh_modelin(rendi, kufijte, caktimet, m, rrezja,
                                   minuta, rng.randrange(10**6))
        if rezultati is None:
            print("MILP s'gjeti zgjidhje", flush=True)
            continue
        x, rez, gap, _ = rezultati

        if rez[0] > m + SAKTESIA and kontrollo(x, rez):
            # Hapi tjetër nis nga zgjidhja e re: kufijtë e rinj janë qendra
            m = rez[0]
            rendi, kufijte, caktimet = nga_x(x)
            rekordi = m_min_i_ruajtur(dalja)
            if rekordi is None or m > rekordi:
                ruaj({"metoda": "lns", "nisja": burimi.name, "seed": seed, "hapi": hapi,
                      "R": rrezja, "minuta": minuta, "M_min": m, "gap": gap,
                      "rezultati": rez, "x": x}, dalja)
            else:
                print(f"Nuk u ruajt: {m:.6f} nuk e kalon {rekordi:.6f}")
        print(f"M_min = {rez[0]:.6f}, më e mira = {m:.6f}, gap = {gap:.3%}, "
              f"koha = {(time.monotonic() - fillimi) / 60:.1f} min", flush=True)
    return m


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--hapa", type=int, default=20, help="sa hapa LNS")
    parser.add_argument("--minuta", type=float, default=15,
                        help="sa minuta ka HiGHS në çdo hap")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--nisja", type=Path, default=NISJA,
                        help="zgjidhja nga e cila niset (si parazgjedhje milp_i_perbashket.json)")
    parser.add_argument("--dalja", type=Path, default=RRUGA,
                        help="ku ruhet zgjidhja më e mirë (si parazgjedhje lns.json)")
    parser.add_argument("--verifiko", action="store_true",
                        help="pa kërkim: kontrollo skedarin e daljes")
    args = parser.parse_args()

    load_data()
    if args.verifiko:
        return verifiko(args.dalja.resolve())
    m = lns(args.hapa, args.minuta, args.seed, args.nisja.resolve(), args.dalja.resolve())
    print(f"\nLNS mbaroi: M_min = {m:.6f}")


if __name__ == "__main__":
    main()
