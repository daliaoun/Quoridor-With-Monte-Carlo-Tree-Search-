"""
Apprentissage de la politique a priori par parties contre soi-même.

    python -m quoridor.apprentissage 400 2500 2     (parties, simulations, générations)

C'est l'idée d'AlphaZero en version très simple :
  1. PUCT joue contre lui-même avec beaucoup de simulations ;
  2. dans chaque position, on note la part des visites de chaque coup ;
  3. un modèle linéaire (softmax) apprend à prédire ces parts directement.
La recherche suivante part donc de ce que la recherche précédente a découvert.
Il n'y a pas de données extérieures : tout vient des parties générées ici.
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .arena import MAX_GAME
from .engine import NB_FEATURES, legal_moves, move_features, new_game, play, seed, winner
from .mcts import PUCT, WEIGHTS_FILE, PUCTLearned


def self_play(job):
    """Une partie : liste de (caractéristiques des coups, parts des visites)."""
    k, sims, weights = job
    np.random.seed(k)
    seed(k)
    kw = {"sims": sims, "p_path": 0.9, "reuse": True}
    agent = PUCT(**kw) if weights is None else PUCTLearned(weights=weights, **kw)
    s = new_game(7, 4)
    for _ in range(k % 5):                       # ouvertures variées
        play(s, np.random.choice(legal_moves(s)))
    data = []
    while winner(s) < 0 and s[5] < MAX_GAME:
        move = agent.choose(s)
        root = agent.root
        share = root.N / root.N.sum()
        data.append((move_features(s, root.moves), share))
        if s[5] < 12:                            # un peu de hasard au début
            move = np.random.choice(root.moves, p=share)
        play(s, move)
    return data


def loss_and_gradient(w, X, y, start, l2=1e-4):
    """Entropie croisée moyenne. `start` : début de chaque position dans X."""
    z = X @ w
    sizes = np.diff(np.append(start, len(z)))
    z = z - np.repeat(np.maximum.reduceat(z, start), sizes)
    e = np.exp(z)
    p = e / np.repeat(np.add.reduceat(e, start), sizes)
    loss = -(y * np.log(p + 1e-12)).sum() / len(start) + l2 * (w ** 2).sum()
    return loss, X.T @ (p - y) / len(start) + 2 * l2 * w


def fit(positions, steps=1500, lr=0.05):
    """Descente de gradient (Adam)."""
    X = np.concatenate([a for a, _ in positions])
    y = np.concatenate([b for _, b in positions])
    start = np.cumsum([0] + [len(b) for _, b in positions[:-1]])
    w, m, v = np.zeros(NB_FEATURES), np.zeros(NB_FEATURES), np.zeros(NB_FEATURES)
    for t in range(1, steps + 1):
        _, g = loss_and_gradient(w, X, y, start)
        m, v = 0.9 * m + 0.1 * g, 0.999 * v + 0.001 * g * g
        w -= lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return w


def evaluate(w, positions):
    """Entropie croisée et part des positions où le premier choix est le bon."""
    X = np.concatenate([a for a, _ in positions])
    y = np.concatenate([b for _, b in positions])
    start = np.cumsum([0] + [len(b) for _, b in positions[:-1]])
    loss, _ = loss_and_gradient(w, X, y, start, l2=0)
    top = np.mean([np.argmax(a @ w) == np.argmax(b) for a, b in positions])
    return loss, top


def train(games, sims, weights=None, seed0=100_000):
    """Une génération : parties, puis ajustement. 10 % des parties servent de test."""
    with ProcessPoolExecutor() as pool:
        data = list(pool.map(self_play, [(seed0 + k, sims, weights) for k in range(games)]))
    cut = max(1, games // 10)
    test = [x for g in data[:cut] for x in g]
    learn = [x for g in data[cut:] for x in g]
    w = fit(learn)
    loss, top = evaluate(w, test)
    print(f"  {len(learn)} positions, test : entropie {loss:.3f}, premier choix identique {100 * top:.0f} %")
    return w, {"positions": len(learn), "entropie": loss, "accord": top}


if __name__ == "__main__":
    games = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    sims = int(sys.argv[2]) if len(sys.argv) > 2 else 2500
    generations = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    w, history = None, []                        # génération 0 : l'heuristique
    for g in range(1, generations + 1):
        print(f"Génération {g} : {games} parties")
        w, infos = train(games, sims, w, seed0=100_000 * g)
        history.append({"generation": g, "parties": games, "simulations": sims, **infos,
                        "poids": w.round(4).tolist()})
        WEIGHTS_FILE.write_text(json.dumps({"poids": history[-1]["poids"], "historique": history},
                                           indent=1), encoding="utf-8")
    print("Poids écrits dans", WEIGHTS_FILE.name)
