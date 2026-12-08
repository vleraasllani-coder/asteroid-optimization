"""Large Neighbourhood Search (LNS): MILP i përbashkët, i përsëritur rreth zgjidhjes më të mirë.

Çfarë bën:
    Përmirëson hap pas hapi zgjidhjen më të mirë. Në çdo hap, MILP i
    përbashkët rizgjedh kufijtë e dritareve dhe asteroidet në një "fqinjësi
    të madhe" përreth zgjidhjes aktuale.

Si funksionon:
    1. Nis nga zgjidhja më e mirë e ruajtur: solutions/milp_i_perbashket.json,
       ose solutions/lns.json nëse ky është më i mirë.
    2. Në çdo hap zgjedh rastësisht një rreze R nga 0.5, 1, 1.5 ose 2 ditë.
    3. Kufijtë aktualë (mesi i pushimit mes dy dritareve fqinje) janë qendra.
       Çdo kufi mund të lëvizë deri në R ditë. Rendi i stacioneve nuk ndryshon.
    4. MILP i përbashkët zgjidh modelin. Nis nga caktimi aktual (nisje e
       ngrohtë), prandaj nuk del kurrë më keq.
    5. Nëse zgjidhja e re është e vlefshme edhe te ESA dhe ka M_min më të
       madh, ruhet te solutions/lns.json dhe hapi tjetër nis prej saj.

Rezultati:
    M_min = 9.524454, e vlefshme edhe te ESA. Zgjidhja është te
    solutions/lns.json. Është më e mira jonë, pak mbi MILP-në e përbashkët
    (9.522).

Pse e përdorëm:
    Rrezja e vogël (0.5) e zgjidh modelin shpejt, por sheh pak. Rrezja e
    madhe (2) sheh më larg, por modeli është më i rëndë. Kur i ndërrojmë
    rastësisht, marrim të dyja: hapa të shpejtë dhe ndonjëherë kërcime më larg.

Si ekzekutohet, nga rrënja e projektit (esa_udp.py e kërkon databazën te
./data/spoc/scheduling/candidates.txt):

    python src/lns.py --hapa 20 --minuta 15 --seed 0   # kërkimi (zgjat orë)
    python src/lns.py --verifiko                       # kontrollon solutions/lns.json

    # nisja dhe dalja mund të zgjidhen, p.sh. për të vazhduar nga SA global:
    python src/lns.py --nisja solutions/sa_global_milp.json --dalja solutions/lns_sa_global.json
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
