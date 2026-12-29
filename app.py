"""
Serveur de l'interface : python app.py puis http://127.0.0.1:5000

Le serveur ne garde aucune partie en mémoire. Le navigateur envoie la liste des
coups joués et le serveur rejoue la partie : annuler un coup revient à en
envoyer un de moins.
"""

import numpy as np
from flask import Flask, jsonify, request, send_from_directory

from quoridor.arena import play_game
from quoridor.engine import (HEADER, legal_moves, move_name, new_game, path_length,
                             play, race_after, seed, winner)
from quoridor.mcts import AGENTS, AlphaBeta, principal_variation

app = Flask(__name__)
MAX_SIMS = 20000


class BadRequest(Exception):
    pass


@app.errorhandler(BadRequest)
def bad_request(error):
    return jsonify(error=str(error)), 400


def read_int(data, key, low, high):
    try:
        x = int(data[key])
    except (KeyError, TypeError, ValueError):
        raise BadRequest(f"Valeur manquante ou invalide : {key}")
    if not low <= x <= high:
        raise BadRequest(f"{key} doit être entre {low} et {high}")
    return x


def read_state(data):
    """Rejoue la partie en vérifiant chaque coup."""
    n = read_int(data, "n", 5, 9)
    if n % 2 == 0:
        raise BadRequest("La taille du plateau doit être impaire")
    s = new_game(n, read_int(data, "walls", 0, 10))
    for move in data.get("moves", []):
        if winner(s) >= 0 or move not in legal_moves(s):
            raise BadRequest("Coup illégal")
        play(s, move)
    return s


def read_agent(data):
    if not isinstance(data, dict) or data.get("name") not in AGENTS:
        raise BadRequest("Algorithme inconnu")
    cls = AGENTS[data["name"]]
    if cls is AlphaBeta:
        return cls(depth=3)
    return cls(sims=read_int(data, "sims", 10, MAX_SIMS),
               p_path=read_int(data, "guided", 0, 100) / 100)


def describe(s):
    """Tout ce dont le navigateur a besoin pour dessiner la position."""
    n = int(s[6])
    walls = []
    for k in range((n - 1) ** 2):
        kind = int(s[HEADER + k])
        if kind:
            walls.append(n * n + k + (kind - 1) * (n - 1) ** 2)
    over = winner(s)
    return {"n": n, "pawns": [int(s[0]), int(s[1])], "left": [int(s[2]), int(s[3])],
            "turn": int(s[4]), "winner": over, "walls": walls,
            "distances": [int(path_length(s, 0)), int(path_length(s, 1))],
            "legal": [] if over >= 0 else [int(m) for m in legal_moves(s)]}


def explain(agent, s, move):
    """Le raisonnement de l'agent : statistiques de la racine, prévisions, courbe."""
    n, root = int(s[6]), agent.root
    race = race_after(s, root.moves)
    out = {"agent": agent.name, "player": root.turn, "move": move, "name": move_name(move, n),
           **agent.report, "candidates": [], "line": [], "history": []}
    if not agent.report["sims"]:
        return out
    order = np.argsort(-root.N, kind="stable")
    chosen = int(np.flatnonzero(root.moves == move)[0])
    top = [chosen] + [int(i) for i in order if i != chosen]
    for i in top:
        if root.N[i] == 0:
            continue
        q = root.W[i] / root.N[i]
        c = {"move": int(root.moves[i]), "name": move_name(int(root.moves[i]), n),
             "visits": int(root.N[i]), "share": float(root.N[i] / root.N.sum()),
             "winrate": float(q if root.turn == 0 else 1 - q), "race": int(race[i])}
        if root.NA is not None:
            code = root.turn * (len(root.NA) // 2) + int(root.moves[i])
            if root.NA[code]:
                a = root.WA[code] / root.NA[code]
                c["amaf"] = float(a if root.turn == 0 else 1 - a)
        if root.prior is not None:
            c["prior"] = float(root.prior[i])
        out["candidates"].append(c)
    out["line"] = [{"move": m, "name": move_name(m, n)} for m in principal_variation(agent, s)]
    out["history"] = [{"sims": int(k), "shares": [float(x[i] / max(1, x.sum())) for i in top[:4]]}
                      for k, x in agent.history]
    return out


@app.get("/")
def index():
    return send_from_directory("web", "index.html")


@app.post("/api/state")
def api_state():
    return jsonify(describe(read_state(request.get_json())))


@app.post("/api/think")
def api_think():
    """L'agent réfléchit sur la position et renvoie son coup avec ses raisons."""
    data = request.get_json()
    s = read_state(data)
    if winner(s) >= 0:
        raise BadRequest("La partie est terminée")
    agent = read_agent(data.get("agent"))
    return jsonify(explain(agent, s, agent.choose(s)))


@app.post("/api/compare")
def api_compare():
    """Le coup que chaque algorithme jouerait dans la même position."""
    data = request.get_json()
    s = read_state(data)
    if winner(s) >= 0:
        raise BadRequest("La partie est terminée")
    rows = []
    for name in AGENTS:
        if name == "Aléatoire":
            continue
        agent = read_agent({**(data.get("agent") or {}), "name": name})
        r = explain(agent, s, agent.choose(s))
        best = r["candidates"][0] if r["candidates"] else {}
        rows.append({"agent": name, "move": r["move"], "name": r["name"], "time": r["time"],
                     "winrate": best.get("winrate"), "share": best.get("share")})
    return jsonify(rows)


@app.post("/api/game")
def api_game():
    """Une partie complète entre deux agents (utilisée pour les séries)."""
    data = request.get_json()
    k = read_int(data, "seed", 0, 10 ** 6)
    np.random.seed(k // 2)               # deux parties de suite : même ouverture
    seed(k // 2)
    a, b = read_agent(data.get("a")), read_agent(data.get("b"))
    a_first = k % 2 == 0
    g = play_game([a, b] if a_first else [b, a], read_int(data, "n", 5, 9),
                  read_int(data, "walls", 0, 10), opening=2)
    ia = 0 if a_first else 1
    return jsonify(a_first=a_first, plies=g["plies"],
                   score=0.5 if g["winner"] < 0 else float(g["winner"] == ia),
                   ms=[1000 * g["times"][i] / max(1, g["moves"][i]) for i in (ia, 1 - ia)])


def warm_up():
    """Compile le code numba avant la première partie (quelques secondes)."""
    s = new_game(5, 2)
    for cls in AGENTS.values():
        cls(sims=20).choose(s) if cls is not AlphaBeta else cls(depth=3).choose(s)


if __name__ == "__main__":
    print("Préparation (compilation au premier lancement)...")
    warm_up()
    print("Interface prête : http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000)
