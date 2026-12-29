"""Parties entre deux agents et matchs équilibrés, en parallèle."""

import math
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .engine import new_game, play, seed, winner

MAX_GAME = 200           # au-delà, la partie est déclarée nulle


def play_game(agents, n=7, walls=4, opening=0):
    """
    Joue une partie. `opening` = nombre de demi-coups aléatoires au début, pour
    ne pas rejouer toujours la même partie. Renvoie un petit dictionnaire.
    """
    from .engine import legal_moves
    s = new_game(n, walls)
    for _ in range(opening):
        play(s, np.random.choice(legal_moves(s)))
    times, sims, nb = [0.0, 0.0], [0, 0], [0, 0]
    while winner(s) < 0 and s[5] < MAX_GAME:
        p = int(s[4])
        play(s, agents[p].choose(s))
        times[p] += agents[p].report["time"]
        sims[p] += agents[p].report["sims"]
        nb[p] += 1
    return {"winner": winner(s), "plies": int(s[5]), "times": times, "sims": sims, "moves": nb}


def _one_pair(job):
    """Deux parties avec la même graine et les couleurs échangées."""
    (cls_a, kw_a), (cls_b, kw_b), n, walls, opening, sd = job
    out = []
    for a_first in (True, False):
        np.random.seed(sd)       # générateur de Python
        seed(sd)                 # générateur de numba (il est séparé)
        a, b = cls_a(**kw_a), cls_b(**kw_b)
        g = play_game([a, b] if a_first else [b, a], n, walls, opening)
        ia = 0 if a_first else 1
        g["score"] = 0.5 if g["winner"] < 0 else float(g["winner"] == ia)
        g["ms_a"] = 1000 * g["times"][ia] / max(1, g["moves"][ia])
        g["ms_b"] = 1000 * g["times"][1 - ia] / max(1, g["moves"][1 - ia])
        g["sims_a"] = g["sims"][ia] / max(1, g["moves"][ia])
        out.append(g)
    return out


def wilson(score, games):
    """Intervalle de confiance à 95 % sur le taux de victoire."""
    z = 1.96
    p = score / games
    mid = (p + z * z / (2 * games)) / (1 + z * z / games)
    half = z * math.sqrt(p * (1 - p) / games + z * z / (4 * games ** 2)) / (1 + z * z / games)
    return mid - half, mid + half


def match(a, b, games=100, n=7, walls=4, opening=2, seed0=0, pool=None):
    """
    a et b sont des couples (classe, paramètres). Chacun joue autant de fois en
    premier qu'en second. Renvoie le résultat vu par a.
    """
    jobs = [(a, b, n, walls, opening, seed0 + k) for k in range(games // 2)]
    if pool is None:
        with ProcessPoolExecutor() as p:
            pairs = list(p.map(_one_pair, jobs))
    else:
        pairs = list(pool.map(_one_pair, jobs))
    gs = [g for pair in pairs for g in pair]
    score = sum(g["score"] for g in gs)
    low, high = wilson(score, len(gs))
    return {"games": len(gs), "winrate": score / len(gs), "low": low, "high": high,
            "draws": sum(g["winner"] < 0 for g in gs),
            "first_wins": sum(g["winner"] == 0 for g in gs) / len(gs),
            "plies": float(np.mean([g["plies"] for g in gs])),
            "ms_a": float(np.mean([g["ms_a"] for g in gs])),
            "ms_b": float(np.mean([g["ms_b"] for g in gs])),
            "sims_a": float(np.mean([g["sims_a"] for g in gs]))}
