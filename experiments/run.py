"""
Toutes les expériences du projet.

    python -m experiments.run                 lance tout (plus d'une heure sur 2 coeurs)
    python -m experiments.run reglages amaf   lance seulement ces expériences
    python -m experiments.run --rapide        10 fois moins de parties, pour essayer

Chaque expérience écrit un fichier resultats/<nom>.json, lu par experiments.figures.
"""

import itertools
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from quoridor.arena import match
from quoridor.engine import legal_moves, nb_codes, new_game, play, playout, seed, winner
from quoridor.mcts import (WEIGHTS_FILE, GRAVE, PPA, PPAF, PUCT, RAVE, SHUSS, UCB, UCT,
                           AlphaBeta, FlatMC, Greedy, PUCTLearned, SequentialHalving, update_amaf)

OUT = Path(__file__).resolve().parent.parent / "resultats"
SCALE = 1.0
SIMS = 1000
P = 0.9                                 # part des coups guidés dans les playouts


def games(k):
    return max(4, 2 * round(k * SCALE / 2))


def show(label, r):
    print(f"  {label:<34} {100 * r['winrate']:5.1f} %  [{100 * r['low']:.0f} ; {100 * r['high']:.0f}]"
          f"  {r['ms_a']:.0f} ms/coup", flush=True)


def reglages(pool):
    """Réglage des constantes, contre un adversaire fixe (alpha-bêta profondeur 2)."""
    rows = []
    ref = (AlphaBeta, {"depth": 2})
    tests = [("UCT", UCT, "c", [0.1, 0.2, 0.3, 0.5, 0.7, 1.0]),
             ("PUCT", PUCT, "c", [0.5, 1.0, 2.0, 3.0, 5.0]),
             ("PUCT", PUCT, "temperature", [0.1, 0.25, 0.5, 1.0]),
             ("GRAVE", GRAVE, "bias", [1e-5, 1e-3, 1e-1, 10.0])]
    for name, cls, param, values in tests:
        for v in values:
            r = match((cls, {"sims": SIMS, "p_path": P, param: v}), ref, games(200),
                      seed0=50_000, pool=pool)
            show(f"{name} {param}={v}", r)
            rows.append({"agent": name, "param": param, "value": v, **r})
    return rows


def playouts(pool):
    """Effet de la politique de playout : de 0 % à 100 % de coups guidés."""
    rows = []
    for name, cls in (("UCT", UCT), ("GRAVE", GRAVE), ("PUCT", PUCT)):
        for p in (0.0, 0.25, 0.5, 0.7, 0.8, 0.9, 0.95, 1.0):
            r = match((cls, {"sims": SIMS, "p_path": p}), (AlphaBeta, {"depth": 2}),
                      games(200), seed0=1000, pool=pool)
            show(f"{name} p={p}", r)
            rows.append({"agent": name, "p": p, **r})
    return rows


def sans_heuristique(pool):
    """Playouts sans connaissance du jeu : chaque algorithme contre UCT."""
    rows = []
    for cls in (FlatMC, UCB, SequentialHalving, SHUSS, RAVE, GRAVE, PPA, PPAF):
        r = match((cls, {"sims": SIMS}), (UCT, {"sims": SIMS}), games(200), seed0=2000, pool=pool)
        show(cls.name, r)
        rows.append({"agent": cls.name, **r})
    return rows


def tournoi(pool):
    """Toutes rondes, playouts guidés, même nombre de simulations."""
    mc = {"sims": SIMS, "p_path": P}
    players = [(FlatMC, mc), (UCB, mc), (SequentialHalving, mc), (SHUSS, mc), (UCT, mc),
               (RAVE, mc), (GRAVE, mc), (PUCT, mc), (PUCTLearned, mc), (Greedy, {}), (AlphaBeta, {"depth": 3})]
    rows = []
    for a, b in itertools.combinations(players, 2):
        r = match(a, b, games(100), seed0=3000, pool=pool)
        show(f"{a[0].name} - {b[0].name}", r)
        rows.append({"a": a[0].name, "b": b[0].name, **r})
    return rows


def budget(pool):
    """Force en fonction du nombre de simulations, contre alpha-bêta profondeur 3."""
    rows = []
    for name, cls in (("UCT", UCT), ("PUCT", PUCT)):
        for sims in (100, 300, 1000, 3000, 10000):
            r = match((cls, {"sims": sims, "p_path": P}), (AlphaBeta, {"depth": 3}),
                      games(200 if sims < 10000 else 100), seed0=4000, pool=pool)
            show(f"{name} {sims} simulations", r)
            rows.append({"agent": name, "sims": sims, **r})
    return rows


def plateaux(pool):
    """Influence de la taille du plateau et du nombre de murs."""
    rows = []
    for n, walls in ((5, 2), (5, 4), (7, 0), (7, 2), (7, 4), (7, 6), (7, 8), (9, 4), (9, 10)):
        kw = {"sims": SIMS, "p_path": P}
        same = match((PUCT, kw), (PUCT, kw), games(100), n, walls, seed0=5000, pool=pool)
        duel = match((PUCT, kw), (UCT, kw), games(100), n, walls, seed0=6000, pool=pool)
        ab = match((PUCT, kw), (AlphaBeta, {"depth": 3}), games(100), n, walls, seed0=7000, pool=pool)
        rows.append({"n": n, "walls": walls, "moves": len(legal_moves(new_game(n, walls))),
                     "plies": same["plies"], "first": same["first_wins"], "draws": same["draws"],
                     "ms": same["ms_a"], "games": same["games"], "vs_uct": duel, "vs_ab": ab})
        print(f"  {n}x{n}, {walls} murs : {same['plies']:.0f} coups, premier joueur "
              f"{100 * same['first_wins']:.0f} %, contre UCT {100 * duel['winrate']:.0f} %, "
              f"contre alpha-bêta {100 * ab['winrate']:.0f} %", flush=True)
    return rows


def _amaf_one(job):
    """
    Sur une position : la vraie valeur de chaque coup (beaucoup de playouts) et sa
    valeur AMAF, calculée seulement avec les coups joués plus tard dans les parties.
    """
    k, p, per_move = job
    np.random.seed(k)
    seed(k)
    s = new_game(7, 4)
    for _ in range(k % 7):
        play(s, np.random.choice(legal_moves(s)))
    if winner(s) >= 0:
        return None
    moves, turn, total = legal_moves(s), int(s[4]), nb_codes(7)
    WA, NA, W = np.zeros(2 * total), np.zeros(2 * total), np.zeros(len(moves))
    played = np.empty(2000, dtype=np.int16)
    for i, move in enumerate(moves):
        for _ in range(per_move):
            t = s.copy()
            played[0] = turn * total + move
            play(t, move)
            r, end = playout(t, p, played, 1, 294)
            W[i] += r
            update_amaf(WA, NA, played, 1, end, r)
    codes = turn * total + moves
    ok = NA[codes] > 0
    q, a = W[ok] / per_move, WA[codes][ok] / NA[codes][ok]
    if turn == 1:
        q, a = 1 - q, 1 - a
    return {"corr": float(np.corrcoef(q, a)[0, 1]), "q": q.tolist(), "amaf": a.tolist(),
            "wall": (moves[ok] >= 49).tolist()}


def amaf(pool):
    """L'AMAF d'un coup ressemble-t-elle à sa vraie valeur ? Tout dépend du playout."""
    rows = []
    for p in (0.0, 0.25, 0.5, 0.7, 0.9):
        res = list(pool.map(_amaf_one, [(k, p, max(50, int(1000 * SCALE))) for k in range(42)]))
        res = [r for r in res if r]
        cors = [r["corr"] for r in res]
        print(f"  p={p} : corrélation {np.mean(cors):.2f}", flush=True)
        rows.append({"p": p, "corr": float(np.mean(cors)),
                     "err": float(1.96 * np.std(cors) / np.sqrt(len(cors))), "example": res[2]})
    return rows


def grave(pool):
    """Pourquoi GRAVE échoue avec des playouts guidés : deux corrections, seules puis ensemble."""
    rows = []
    kw, ref = {"sims": SIMS, "p_path": P}, (AlphaBeta, {"depth": 2})
    for label, cls, extra in (
            ("GRAVE", GRAVE, {}),
            ("ref = 10", GRAVE, {"ref": 10}),
            ("ref = 25", GRAVE, {"ref": 25}),
            ("ref = 200", GRAVE, {"ref": 200}),
            ("AMAF des 4 premiers coups", GRAVE, {"horizon": 4}),
            ("exploration c = 0,2", GRAVE, {"c": 0.2}),
            ("les deux", GRAVE, {"horizon": 4, "c": 0.2}),
            ("UCT", UCT, {})):
        r = match((cls, {**kw, **extra}), ref, games(300), seed0=9000, pool=pool)
        show(label, r)
        rows.append({"agent": label, **r})
    return rows


def grave_duel(pool):
    """GRAVE réparé (4 premiers coups, exploration 0,2) directement contre UCT."""
    rows = []
    fix = {"horizon": 4, "c": 0.2}
    for label, kw, extra in (
            ("GRAVE d'origine, 1 000 simulations", {"sims": SIMS, "p_path": P}, {}),
            ("GRAVE réparé, 1 000 simulations", {"sims": SIMS, "p_path": P}, fix),
            ("GRAVE réparé, 30 ms par coup", {"seconds": 0.03, "p_path": P}, fix),
            ("GRAVE réparé, playouts aléatoires", {"sims": SIMS}, fix)):
        r = match((GRAVE, {**kw, **extra}), (UCT, kw), games(300), seed0=15_000, pool=pool)
        show(label, r)
        rows.append({"agent": label, **r})
    return rows


def ablation(pool):
    """Ce que chaque ingrédient apporte à PUCT, contre alpha-bêta profondeur 3."""
    rows = []
    kw, ref = {"sims": SIMS, "p_path": P}, (AlphaBeta, {"depth": 3})
    for label, cls, extra in (
            ("Heuristique seule, sans recherche", Greedy, {}),
            ("PUCT sans a priori", PUCT, {**kw, "temperature": 1e9}),
            ("PUCT sans playout", PUCT, {**kw, "leaf": "distance"}),
            ("PUCT", PUCT, kw),
            ("PUCT + arbre conservé", PUCT, {**kw, "reuse": True}),
            ("A priori appris, sans recherche", PUCTLearned, {"sims": 1}),
            ("PUCT appris + arbre conservé", PUCTLearned, {**kw, "reuse": True})):
        r = match((cls, extra), ref, games(300), seed0=10_000, pool=pool)
        show(label, r)
        rows.append({"agent": label, **r})
    return rows


def generations(pool):
    """Chaque génération contre l'heuristique de départ et contre la précédente."""
    history = json.loads(WEIGHTS_FILE.read_text(encoding="utf-8"))["historique"]
    kw = {"sims": SIMS, "p_path": P, "reuse": True}
    rows = []
    for i, h in enumerate(history):
        me = (PUCTLearned, {**kw, "weights": h["poids"]})
        old = (PUCT, kw) if i == 0 else (PUCTLearned, {**kw, "weights": history[i - 1]["poids"]})
        a = match(me, (PUCT, kw), games(300), seed0=13_000, pool=pool)
        b = a if i == 0 else match(me, old, games(300), seed0=14_000, pool=pool)
        show(f"génération {i + 1} - heuristique", a)
        show(f"génération {i + 1} - précédente", b)
        rows.append({"generation": i + 1, "vs_heuristique": a, "vs_precedente": b})
    return rows


def appris(pool):
    """La politique apprise contre l'heuristique écrite à la main, à arbre conservé."""
    rows = []
    kw = {"p_path": P, "reuse": True}
    for n, walls in ((5, 3), (7, 4), (9, 10)):
        for sims in (100, 1000):
            r = match((PUCTLearned, {**kw, "sims": sims}), (PUCT, {**kw, "sims": sims}),
                      games(200), n, walls, seed0=11_000, pool=pool)
            show(f"{n}x{n}, {walls} murs, {sims} sim.", r)
            rows.append({"n": n, "walls": walls, "sims": sims, **r})
    return rows


def alphabeta(pool):
    """Contre un alpha-bêta itératif de plus en plus fort (le temps est mesuré)."""
    rows = []
    kw = {"sims": SIMS, "p_path": P, "reuse": True}
    for nodes in (300, 1000, 3000, 10000):
        for cls in (PUCT, PUCTLearned):
            r = match((cls, kw), (AlphaBeta, {"max_nodes": nodes}), games(100),
                      seed0=12_000, pool=pool)
            show(f"{cls.name} - alpha-bêta {nodes} noeuds ({r['ms_b']:.0f} ms)", r)
            rows.append({"agent": cls.name, "nodes": nodes, **r})
    return rows


def temps(pool):
    """Même temps de réflexion au lieu du même nombre de simulations."""
    rows = []
    players = [("UCT", UCT, P), ("PUCT", PUCT, P), ("PUCT appris", PUCTLearned, P), ("GRAVE", GRAVE, P),
               ("UCT aléatoire", UCT, 0.0), ("GRAVE aléatoire", GRAVE, 0.0), ("PPAF", PPAF, 0.0)]
    for name, cls, p in players:
        r = match((cls, {"seconds": 0.05, "p_path": p}), (AlphaBeta, {"depth": 2}),
                  games(100), seed0=8000, pool=pool)
        show(name, r)
        rows.append({"agent": name, **r})
    return rows


ALL = {f.__name__: f for f in (reglages, playouts, sans_heuristique, amaf, grave, grave_duel, tournoi,
                               budget, plateaux, ablation, generations, appris,
                               alphabeta, temps)}

if __name__ == "__main__":
    args = sys.argv[1:]
    if "--rapide" in args:
        args.remove("--rapide")
        SCALE = 0.1
        OUT = OUT / "essai_rapide"
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor() as pool:
        for name in args or ALL:
            print(f"{name} : {ALL[name].__doc__.strip()}", flush=True)
            start = time.time()
            rows = ALL[name](pool)
            (OUT / f"{name}.json").write_text(json.dumps(rows), encoding="utf-8")
            print(f"  terminé en {(time.time() - start) / 60:.1f} min\n", flush=True)
