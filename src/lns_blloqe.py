"""LNS me blloqe: shkatërro dhe rindërto disa stacione njëherësh me MILP.

Çfarë bën:
    Përmirëson një zgjidhje ekzistuese pa e ndryshuar rendin e stacioneve.
    Në çdo hap zgjedh një bllok me 3-7 stacione njëri pas tjetrit në rend,
    "i zbraz" ato dhe i rindërton me një MILP të saktë.

Si funksionon:
    1. Nisja: një zgjidhje e ruajtur (si parazgjedhje solutions/sa_global_milp.json,
       pra rezultati i SA global + MILP).
    2. Në çdo hap zgjidhet një bllok stacionesh k0..k1 në rend. Shumicën e
       herëve blloku përfshin stacionin më të dobët (atë me M_min më të vogël).
    3. Stacionet jashtë bllokut mbajnë asteroidet dhe dritaret e tyre. Për
       stacionet e bllokut, MILP-ja zgjedh njëkohësisht:
       - cilët asteroide marrin (nga ata që s'janë te stacionet e tjera);
       - ku bien kufijtë mes dritareve brenda bllokut.
       Kufijtë modelohen me variabla binare z[k, θ] = 1 kur kufiri k është
       pas momentit θ; ato duhet të jenë monotone (1, 1, ..., 0, 0).
    4. Objektivi: maksimizo minimumin e bllokut, plus një shpërblim të vogël
       (0.02 ×) për minimumin e secilit stacion deri në 9.60. Kështu MILP-ja
       ngre edhe stacionet e tjera të dobëta, jo vetëm më të dobëtin.
    5. Pranimi "leximin": i rendisim 12 minimumet e stacioneve nga më i
       vogli te më i madhi dhe pranojmë zgjidhjen e re nëse ky varg është më
       i mirë (krahasohet i pari; nëse janë të barabartë, i dyti; e kështu me
       radhë). Kështu kërkimi ecën edhe kur M_min s'ndryshon, por stacionet
       e tjera të dobëta përmirësohen; kjo e hap rrugën për përmirësim të
       M_min në hapat e ardhshëm.

Rezultati:
    E ekzekutuam mbi zgjidhjen përfundimtare (M_min = 9.592188). Në rreth
    1000 hapa, me blloqe deri në 10 stacione, nuk gjeti përmirësim të M_min:
    zgjidhja është optimum lokal për këtë lloj lëvizjeje. MILP-ja mbi të
    gjithë 12 stacionet tregoi se për këtë rend M_min s'mund të kalojë 9.600.

Pse e përdorëm:
    LNS-ja e zakonshme (src/lns.py) lëviz të gjithë kufijtë pak nga pak dhe
    ngec. Duke rindërtuar plotësisht disa stacione njëherësh, ky algoritëm
    gjen ndërrime asteroidesh mes stacioneve që LNS-ja tjetër s'i gjen.

Si ekzekutohet, nga rrënja e projektit:

    python src/lns_blloqe.py --nisja solutions/sa_global.json --dalja solutions/sa_global.json --minuta 30

    # një bllok i vetëm dhe kufiri i sipërm (p.sh. të gjithë 12 stacionet, 2 orë):
    python src/lns_blloqe.py --nisja solutions/sa_global.json --blloku 0 11 --sekonda 7200 --shperblimi 0
"""
import argparse
import json
import random
import time
from pathlib import Path

import highspy
import numpy as np

from evaluate import N_ASTEROIDE, N_STACIONE, build_x, evaluate, is_valid, load_data
from ils import kontrollo

RRENJA = Path(__file__).resolve().parent.parent
NISJA = RRENJA / "solutions" / "sa_global_milp.json"
DALJA = RRENJA / "solutions" / "sa_global.json"
HENDEKU = 1.0001          # pushimi mes dritareve
GJYSMA = HENDEKU / 2      # kufiri është në mes të pushimit
EPS = 1e-7
MAX_MUNDESI = 7           # get_bounds() i ESA-s nuk lejon opportunity_id më të madh
SHPERBLIMI = 0.02         # pesha e minimumit të secilit stacion në objektiv
TAVANI = 9.60             # minimumi i stacionit mbi këtë s'shpërblehet më


def tabela_e_mundesive():
    """Të gjitha mbërritjet e lejuara si vektorë numpy: asteroid, stacion, nr, kohë, masa."""
    db = load_data()
    rreshtat = [(a, s, o, m[0], m[1], m[2], m[3])
                for a in db for s in db[a]
                for o, m in enumerate(db[a][s], start=1) if o <= MAX_MUNDESI]
    r = np.array(rreshtat, dtype=float)
    return dict(ast=r[:, 0].astype(int), st=r[:, 1].astype(int), opp=r[:, 2].astype(int),
                t=r[:, 3], m=r[:, 4:7])


D = None  # tabela e mundësive, ndërtohet në main()


def nga_x(x):
    """Nga vektori x: indekset e mbërritjeve të zgjedhura në tabelën D."""
    celesi = {(a, s, o): i for i, (a, s, o) in enumerate(zip(D["ast"], D["st"], D["opp"]))}
    return np.array([celesi[(int(x[i]), int(x[i + 1]), int(x[i + 2]))]
                     for i in range(2 * N_STACIONE, len(x), 3) if int(x[i + 1]) != 0], dtype=int)


def ne_x(zgjedhurat):
    """Nga indekset e zgjedhura: vektori x, me dritaret [mbërritja e parë, e fundit]."""
    caktimet = {int(D["ast"][i]): (int(D["st"][i]), int(D["opp"][i])) for i in zgjedhurat}
    dritaret = []
    for s in range(1, N_STACIONE + 1):
        kohet = D["t"][zgjedhurat][D["st"][zgjedhurat] == s]
        dritaret.append([float(kohet.min()), float(kohet.max())])
    return build_x(dritaret, caktimet)


def minimumet(zgjedhurat):
    """Masa më e vogël (mbi 3 materialet) për secilin nga 12 stacionet."""
    M = np.zeros((N_STACIONE + 1, 3))
    np.add.at(M, D["st"][zgjedhurat], D["m"][zgjedhurat])
    return M[1:].min(axis=1)


def rindertoj(rendi, zgjedhurat, k0, k1, sekonda, seed, shperblimi=SHPERBLIMI, info=None):
    """MILP që rindërton stacionet në pozitat k0..k1 të rendit. Kthen zgjedhurat e reja.

    Nëse jepet fjalori info, aty shkruhen statusi i HiGHS-it dhe kufiri i sipërm
    që provon zgjidhësi për objektivin (me shperblimi=0, ky është kufiri për M_min).
    """
    blloku = rendi[k0:k1 + 1]
    pozita = {s: k for k, s in enumerate(rendi)}
    mbajme = np.array([i for i in zgjedhurat if D["st"][i] not in blloku], dtype=int)
    te_perdorur = set(D["ast"][mbajme])
    kohet_e = lambda s: D["t"][zgjedhurat[D["st"][zgjedhurat] == s]]
    # Blloku duhet të qëndrojë mes stacionit para tij dhe atij pas tij
    L = kohet_e(rendi[k0 - 1]).max() + HENDEKU + 1e-6 if k0 > 0 else -1e9
    U = kohet_e(rendi[k1 + 1]).min() - HENDEKU - 1e-6 if k1 < N_STACIONE - 1 else 1e9

    # Variablat x: mbërritjet e mundshme për stacionet e bllokut
    xs, majtas, djathtas = [], [], []
    for i in range(len(D["t"])):
        s = D["st"][i]
        if s not in blloku or D["ast"][i] in te_perdorur or not (L <= D["t"][i] <= U):
            continue
        v, t, k = len(xs), D["t"][i], pozita[s]
        xs.append(i)
        if k > k0:   # kufiri k-1 duhet të jetë para t - gjysma
            djathtas.append((v, k - 1, t - GJYSMA + EPS))
        if k < k1:   # kufiri k duhet të jetë pas t + gjysma
            majtas.append((v, k, t + GJYSMA))
    xs = np.array(xs, dtype=int)
    momentet = {k: sorted({th for _, kk, th in majtas + djathtas if kk == k}) for k in range(k0, k1)}
    zid, nz = {}, 0
    for k in momentet:
        for th in momentet[k]:
            zid[(k, th)] = len(xs) + nz
            nz += 1
    nx = len(xs); T = nx + nz; nb = len(blloku); nv = T + 1 + nb

    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("time_limit", float(sekonda))
    h.setOptionValue("random_seed", int(seed))
    h.setOptionValue("mip_rel_gap", 1e-8)
    h.setOptionValue("mip_abs_gap", 1e-7)
    h.setOptionValue("mip_heuristic_effort", 0.05)
    inf = highspy.kHighsInf
    # Variablat: x (binare), z (binare), T = minimumi i bllokut, y_s = minimumi i stacionit s
    lb = np.zeros(nv); ub = np.ones(nv); ub[T] = inf; ub[T + 1:] = TAVANI
    kosto = np.zeros(nv); kosto[T] = -1.0; kosto[T + 1:] = -shperblimi
    h.addVars(nv, lb, ub)
    h.changeColsCost(nv, np.arange(nv, dtype=np.int32), kosto)
    h.changeColsIntegrality(T, np.arange(T, dtype=np.int32),
                            np.array([highspy.HighsVarType.kInteger] * T))
    shto = lambda lo, up, idx, val: h.addRow(lo, up, len(idx), np.asarray(idx, np.int32),
                                             np.asarray(val, float))
    a = D["ast"][xs]
    for ast in np.unique(a):                       # çdo asteroid më së shumti një herë
        idx = np.where(a == ast)[0]
        if len(idx) > 1:
            shto(-inf, 1.0, idx, np.ones(len(idx)))
    st = D["st"][xs]
    for j, s in enumerate(blloku):                 # T ≤ masa, y_s ≤ masa (për çdo material)
        idx = np.where(st == s)[0]
        for m in range(3):
            shto(0.0, inf, np.append(idx, T), np.append(D["m"][xs[idx], m], -1.0))
            shto(0.0, inf, np.append(idx, T + 1 + j), np.append(D["m"][xs[idx], m], -1.0))
    for k, th in momentet.items():                 # z monotone: z[θ1] ≥ z[θ2] ≥ ...
        for j in range(len(th) - 1):
            shto(0.0, inf, [zid[(k, th[j])], zid[(k, th[j + 1])]], [1.0, -1.0])
    for v, k, th in majtas:                        # x ≤ z: kufiri pas mbërritjes
        shto(-inf, 0.0, [v, zid[(k, th)]], [1.0, -1.0])
    for v, k, th in djathtas:                      # x + z ≤ 1: kufiri para mbërritjes
        shto(-inf, 1.0, [v, zid[(k, th)]], [1.0, 1.0])

    # Nisja e ngrohtë: zgjidhja aktuale e bllokut
    aktuale = set(int(i) for i in zgjedhurat if D["st"][i] in blloku)
    nisja = np.zeros(nv)
    for v, i in enumerate(xs):
        nisja[v] = 1.0 if int(i) in aktuale else 0.0
    for k in momentet:
        kufiri = (kohet_e(rendi[k]).max() + kohet_e(rendi[k + 1]).min()) / 2
        for th in momentet[k]:
            nisja[zid[(k, th)]] = 1.0 if kufiri >= th else 0.0
    mb = minimumet(zgjedhurat)[np.array(blloku) - 1]
    nisja[T] = mb.min(); nisja[T + 1:] = np.minimum(mb, TAVANI)
    hs = highspy.HighsSolution(); hs.col_value = list(nisja); h.setSolution(hs)

    h.run()
    if info is not None:
        info["statusi"] = h.modelStatusToString(h.getModelStatus())
        info["kufiri"] = -h.getInfo().mip_dual_bound
        info["objektivi"] = -h.getInfo().objective_function_value
    vlerat = np.array(h.getSolution().col_value)
    if len(vlerat) < nv:
        return None
    return np.concatenate([mbajme, xs[vlerat[:nx] > 0.5]]).astype(int)


def lns_blloqe(nisja, dalja, minuta, sekonda, seed):
    rng = random.Random(seed)
    with open(nisja, encoding="utf-8") as f:
        e_ruajtur = json.load(f)
    x = e_ruajtur["x"]
    rendi = [s for _, s in sorted(zip(x[0:2 * N_STACIONE:2], range(1, N_STACIONE + 1)))]
    zgjedhurat = nga_x(x)
    me_e_mira = evaluate(x)[0]
    print(f"Nisja nga {Path(nisja).name}: M_min = {me_e_mira:.6f}, rendi = {rendi}", flush=True)

    fillimi, hapi = time.monotonic(), 0
    while time.monotonic() - fillimi < 60 * minuta:
        hapi += 1
        mv = minimumet(zgjedhurat)
        madhesia = rng.randint(3, 7)
        # Qendra e bllokut: zakonisht stacioni i dobët, ndonjëherë i rastit
        if rng.random() < 0.7:
            peshat = np.exp(-(mv[np.array(rendi) - 1] - mv.min()) / 0.01)
            qendra = rng.choices(range(N_STACIONE), weights=peshat)[0]
        else:
            qendra = rng.randrange(N_STACIONE)
        k0 = int(np.clip(qendra - rng.randrange(madhesia), 0, N_STACIONE - madhesia))
        k1 = k0 + madhesia - 1
        e_re = rindertoj(rendi, zgjedhurat, k0, k1, sekonda, rng.randrange(1 << 20))
        if e_re is None or any((D["st"][e_re] == s).sum() == 0 for s in range(1, N_STACIONE + 1)):
            continue
        x_ri = ne_x(e_re)
        rez = evaluate(x_ri)
        e_re_rend, e_vjeter_rend = np.sort(minimumet(e_re)), np.sort(mv)
        if is_valid(rez) and tuple(np.round(e_re_rend, 7)) > tuple(np.round(e_vjeter_rend, 7)):
            zgjedhurat = e_re
            if rez[0] > me_e_mira + 1e-9:
                print(f"Hapi {hapi}, blloku {k0}-{k1}: M_min = {rez[0]:.6f} "
                      f"({(time.monotonic() - fillimi) / 60:.1f} min)", flush=True)
                if kontrollo(x_ri, rez):
                    me_e_mira = rez[0]
                    ruaj(x_ri, rez, rendi, nisja, seed, dalja)
    return me_e_mira


def ruaj(x, rez, rendi, nisja, seed, dalja):
    """Ruhet vetëm nëse e kalon zgjidhjen që është tashmë te skedari i daljes."""
    if Path(dalja).exists():
        with open(dalja, encoding="utf-8") as f:
            if evaluate(json.load(f)["x"])[0] >= rez[0]:
                return
    with open(dalja, "w", encoding="utf-8") as f:
        json.dump({"metoda": "SA global + MILP + LNS me blloqe", "nisja": Path(nisja).name,
                   "seed": seed, "rendi": rendi, "M_min": rez[0], "rezultati": rez, "x": x}, f)
    print(f"U ruajt te {Path(dalja).name}", flush=True)


def nje_bllok(nisja, dalja, k0, k1, sekonda, seed, shperblimi):
    """Një rindërtim i vetëm i pozitave k0..k1, me kohë të gjatë, dhe kufiri i sipërm.

    Me --blloku 0 11 dhe --shperblimi 0, modeli përmban të gjithë problemin për rendin
    e dhënë të stacioneve: të gjithë kufijtë e dritareve janë të lirë dhe të gjithë
    asteroidet mund të ricaktohen. Kufiri që provon HiGHS është atëherë kufi i sipërm
    për M_min të çdo zgjidhjeje me këtë rend stacionesh.
    """
    with open(nisja, encoding="utf-8") as f:
        x = json.load(f)["x"]
    rendi = [s for _, s in sorted(zip(x[0:2 * N_STACIONE:2], range(1, N_STACIONE + 1)))]
    zgjedhurat = nga_x(x)
    print(f"Nisja nga {Path(nisja).name}: M_min = {evaluate(x)[0]:.6f}, rendi = {rendi}")
    print(f"Blloku {k0}-{k1} ({k1 - k0 + 1} stacione), {sekonda:.0f} s, shpërblimi = {shperblimi}", flush=True)
    info = {}
    e_re = rindertoj(rendi, zgjedhurat, k0, k1, sekonda, seed, shperblimi, info)
    print(f"HiGHS: {info['statusi']}, objektivi = {info['objektivi']:.6f}, kufiri i sipërm = {info['kufiri']:.6f}")
    if e_re is None:
        return
    x_ri = ne_x(e_re)
    rez = evaluate(x_ri)
    print(f"M_min i zgjidhjes së gjetur = {rez[0]:.6f}, e vlefshme: {is_valid(rez)}")
    if is_valid(rez) and rez[0] > evaluate(x)[0] + 1e-9 and kontrollo(x_ri, rez):
        ruaj(x_ri, rez, rendi, nisja, seed, dalja)


def main():
    global D
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--nisja", default=str(NISJA), help="zgjidhja nga e cila niset")
    parser.add_argument("--dalja", default=str(DALJA), help="ku ruhet zgjidhja më e mirë")
    parser.add_argument("--minuta", type=float, default=90, help="sa minuta zgjat kërkimi")
    parser.add_argument("--sekonda", type=float, default=30, help="sekonda për çdo MILP")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--blloku", type=int, nargs=2, metavar=("K0", "K1"),
                        help="pa kërkim: rindërto vetëm pozitat K0..K1 të rendit (0..11) dhe "
                             "printo kufirin e sipërm; p.sh. --blloku 0 11 për të gjithë stacionet")
    parser.add_argument("--shperblimi", type=float, default=SHPERBLIMI,
                        help="pesha e minimumeve të stacioneve; 0 = kufiri i printuar vlen për M_min")
    args = parser.parse_args()
    D = tabela_e_mundesive()
    if args.blloku:
        return nje_bllok(args.nisja, args.dalja, *args.blloku, args.sekonda, args.seed, args.shperblimi)
    m = lns_blloqe(args.nisja, args.dalja, args.minuta, args.sekonda, args.seed)
    print(f"\nLNS me blloqe mbaroi: M_min = {m:.6f}")


if __name__ == "__main__":
    main()
