"""Vlerësuesi: kontrollon një zgjidhje dhe i jep notë.

Çfarë bën:
    Merr një zgjidhje dhe tregon dy gjëra: a i respekton rregullat e ESA-s
    dhe sa e mirë është. Nota quhet M_min: masa më e vogël që merr cilido
    stacion nga cilido material. Sa më e madhe, aq më mirë.

Si funksionon:
    1. Lexon databazën: kur mund të mbërrijë çdo asteroid te çdo stacion
       dhe sa material sjell.
    2. Kontrollon që çdo asteroid shfaqet saktësisht një herë.
    3. Kontrollon që dritaret e stacioneve nuk prekin njëra-tjetrën dhe
       që mes tyre ka të paktën 1 ditë pushim (si te ESA).
    4. Kontrollon që çdo asteroid mbërrin kur stacioni i tij është i hapur.
    5. Mbledh materialet për çdo stacion dhe gjen më të voglin: ky është M_min.

Rezultati:
    Nuk kërkon zgjidhje, vetëm i vlerëson. Për 202 zgjidhje jep të njëjtën
    notë si kodi zyrtar i ESA-s.

Pse e përdorëm:
    Çdo algoritëm ka nevojë për një gjyqtar të saktë që i thotë sa e mirë
    është zgjidhja.

Si ekzekutohet (testet):  python src/evaluate.py
"""
import json
from collections import Counter
from pathlib import Path

# Rruga llogaritet nga vendi i këtij skedari, që të punojë nga çdo dosje
DATA_PATH = (Path(__file__).resolve().parent.parent
             / "data" / "spoc" / "scheduling" / "candidates.txt")

N_ASTEROIDE = 340
N_STACIONE = 12
N_MATERIALE = 3
DITE_MAX = 80.0
N_KOHE = 2 * N_STACIONE                   # 24 kohë dritaresh
GJATESIA_X = N_KOHE + 3 * N_ASTEROIDE     # 24 + 1020 = 1044

_db = None  # databaza ruhet këtu pas leximit të parë


def load_data():
    """Kthen {asteroid: {stacion: [[T_arr, mA, mB, mC], ...]}} me çelësa int."""
    global _db
    if _db is None:
        with open(DATA_PATH, encoding="utf-8") as f:
            raw = json.load(f)
        # Në JSON çelësat janë tekst ("1"), i kthejmë në numra (1)
        _db = {int(a): {int(s): mundesite for s, mundesite in stacionet.items()}
               for a, stacionet in raw.items()}
    return _db


def evaluate(x):
    """Kthen [M_min, eq1, eq2, ineq1, ineq2].

    M_min : masa më e vogël mbi 12 stacione × 3 materiale (e maksimizojmë)
    eq1   : sa asteroide mungojnë ose përsëriten (plus ID që nuk ekzistojnë)
    eq2   : sa caktime kanë stacion ose opportunity_id të pavlefshëm
    ineq1 : 1 - hendeku minimal mes dritareve fqinje
    ineq2 : sa asteroide mbërrijnë jashtë dritares së stacionit

    Caktimet e pavlefshme nuk sjellin masë.
    """
    db = load_data()
    if len(x) != GJATESIA_X:
        raise ValueError(f"x duhet të ketë {GJATESIA_X} elemente, ka {len(x)}")

    # --- Ndarja e vektorit në dritare dhe caktime ---
    dritaret = [(x[2 * i], x[2 * i + 1]) for i in range(N_STACIONE)]
    for s, (ti, tf) in enumerate(dritaret, start=1):
        if not 0 <= ti <= tf <= DITE_MAX:
            raise ValueError(f"Dritare e pamundur te stacioni {s}: [{ti}, {tf}]")
    caktimet = [x[i:i + 3] for i in range(N_KOHE, GJATESIA_X, 3)]

    # --- eq1: çdo asteroid 1..340 duhet të shfaqet saktësisht një herë ---
    numri = Counter(c[0] for c in caktimet)
    eq1 = sum(numri[a] != 1 for a in range(1, N_ASTEROIDE + 1))
    eq1 += sum(a not in db for a in numri)

    # --- ineq1: i rendisim dritaret sipas fillimit dhe matim hendeqet ---
    # Hendek negativ do të thotë se dritaret mbivendosen
    rend = sorted(dritaret)
    hendeku_min = min(rend[i + 1][0] - rend[i][1] for i in range(N_STACIONE - 1))
    ineq1 = 1 - hendeku_min

    # --- eq2, ineq2 dhe masat ---
    eq2 = 0
    ineq2 = 0
    masat = [[0.0] * N_MATERIALE for _ in range(N_STACIONE)]
    te_pare = set()  # që një asteroid i përsëritur të mos numërohet dy herë
    for a, s, o in caktimet:
        if a not in db or s == 0:
            continue  # ID e panjohur (te eq1) ose asteroid i pacaktuar
        mundesite = db[a].get(s, [])
        # Indekset fillojnë nga 1: pa këtë kontroll, o=0 do lexonte listën nga fundi
        if o != int(o) or not 1 <= o <= len(mundesite):
            eq2 += 1
            continue
        t_arr, *masa = mundesite[int(o) - 1]
        ti, tf = dritaret[int(s) - 1]
        if not ti <= t_arr <= tf:
            ineq2 += 1
            continue
        if a in te_pare:
            continue
        te_pare.add(a)
        for m in range(N_MATERIALE):
            masat[int(s) - 1][m] += masa[m]

    M_min = min(min(rreshti) for rreshti in masat)
    return [M_min, eq1, eq2, ineq1, ineq2]


def is_valid(rezultati):
    """E vlefshme kur eq1=0, eq2=0, ineq1<=0, ineq2=0.

    ineq1 <= 0 do të thotë hendek të paktën 1 ditë, njësoj si rregulli i ESA-s
    ("satisfied when zero or smaller").
    """
    _, eq1, eq2, ineq1, ineq2 = rezultati
    return eq1 == 0 and eq2 == 0 and ineq1 <= 0 and ineq2 == 0


def build_x(dritaret, caktimet):
    """Ndërton x nga 12 çifte [T_i, T_f] dhe {asteroid: (stacion, mundesi)}."""
    if len(dritaret) != N_STACIONE:
        raise ValueError("Duhen saktësisht 12 dritare")
    te_panjohur = [a for a in caktimet if not 1 <= a <= N_ASTEROIDE]
    if te_panjohur:
        raise ValueError(f"Asteroide që nuk ekzistojnë: {te_panjohur}")
    x = [float(t) for ti, tf in dritaret for t in (ti, tf)]
    for a in range(1, N_ASTEROIDE + 1):
        # Asteroidi që mungon merr stacion 0 (i pacaktuar)
        s, o = caktimet.get(a, (0, 0))
        x += [a, s, o]
    return x


def _test():
    # 12 dritare me gjatësi 5 ditë dhe hendek 1.5 ditë: ineq1 duhet -0.5
    dritaret = [[6.5 * i, 6.5 * i + 5] for i in range(N_STACIONE)]
    db = load_data()

    def provo(emri, x, pritet, vlefshme):
        r = evaluate(x)
        print(f"{emri}\n   [M_min, eq1, eq2, ineq1, ineq2] = {r}"
              f"  e vlefshme: {is_valid(r)}")
        assert r == pritet and is_valid(r) == vlefshme, f"priteshin {pritet}"

    bosh = build_x(dritaret, {})
    assert len(bosh) == GJATESIA_X
    provo("1. Asnjë asteroid i caktuar", bosh, [0, 0, 0, -0.5, 0], True)

    # Asteroidi 1 mbërrin te stacioni 1 në ditën 73.28, por dritarja është [0, 5]
    provo("2. Asteroid jashtë dritares", build_x(dritaret, {1: (1, 1)}),
          [0, 0, 0, -0.5, 1], False)

    # Asteroidi 1 ka vetëm një mundësi te stacioni 1
    provo("3. opportunity_id = 99", build_x(dritaret, {1: (1, 99)}),
          [0, 0, 1, -0.5, 0], False)
    provo("4. opportunity_id = 0", build_x(dritaret, {1: (1, 0)}),
          [0, 0, 1, -0.5, 0], False)

    # Asteroidi 2 zëvendësohet me 1: mungon 2 dhe përsëritet 1
    x = list(bosh)
    x[N_KOHE + 3] = 1
    provo("5. Asteroid i përsëritur", x, [0, 2, 0, -0.5, 0], False)

    # Hendek saktësisht 1 ditë: ESA kërkon të paktën 1 ditë, prandaj lejohet
    ngjitur = [list(d) for d in dritaret]
    ngjitur[1][0] = 6.0
    provo("6. Hendek saktësisht 1 ditë", build_x(ngjitur, {}),
          [0, 0, 0, 0, 0], True)

    # Hendek 0.5 ditë: më pak se 1, prandaj s'lejohet
    ngjitur[1][0] = 5.5
    provo("6b. Hendek 0.5 ditë", build_x(ngjitur, {}),
          [0, 0, 0, 0.5, 0], False)

    # Kontroll i masave: çdo asteroid merr mundësinë e parë brenda një dritareje
    caktimet = {}
    pritje = [[0.0] * N_MATERIALE for _ in range(N_STACIONE)]
    for a, stacionet in db.items():
        gjetur = [(s, i, opp) for s, lista in stacionet.items()
                  for i, opp in enumerate(lista, start=1)
                  if dritaret[s - 1][0] <= opp[0] <= dritaret[s - 1][1]]
        if gjetur:
            s, i, opp = gjetur[0]
            caktimet[a] = (s, i)
            for m in range(N_MATERIALE):
                pritje[s - 1][m] += opp[m + 1]
    print(f"   (testi 7 cakton {len(caktimet)} asteroide)")
    provo("7. Caktim i vlefshëm me masa", build_x(dritaret, caktimet),
          [min(map(min, pritje)), 0, 0, -0.5, 0], True)

    print("\nTë gjitha testet kaluan.")


if __name__ == "__main__":
    _test()
