"""Vérifie les algorithmes de recherche et le serveur."""
import numpy as np
import pytest

from quoridor.engine import (adapt, legal_moves, move_features, nb_codes, new_game, path_length,
                             play, policy_codes, seed)
from quoridor.mcts import (AGENTS, GRAVE, PUCT, RAVE, UCT, AlphaBeta, distance_value,
                           update_amaf)

SEARCH = [a for n, a in AGENTS.items() if n not in ("Aléatoire",)]


def setup_function():
    np.random.seed(0)
    seed(0)


@pytest.mark.parametrize("cls", SEARCH)
@pytest.mark.parametrize("player", [0, 1])
def test_takes_an_immediate_win(cls, player):
    s = new_game(5, 2)
    s[0], s[1], s[4] = 1 * 5 + 0, 3 * 5 + 4, player       # chacun à un pas du but
    move = cls(sims=1000).choose(s)
    assert move == (0 if player == 0 else 4 * 5 + 4)


@pytest.mark.parametrize("cls", SEARCH)
def test_does_not_modify_the_position(cls):
    s = new_game(5, 2)
    before = s.copy()
    assert cls(sims=100).choose(s) in legal_moves(s)
    assert (s == before).all()


def test_visits_add_up():
    agent = UCT(sims=500)
    agent.choose(new_game(7, 4))
    assert agent.root.N.sum() == agent.root.total == 500
    assert (agent.root.W <= agent.root.N).all()


def test_two_wall_orders_reach_the_same_node():
    a, b = new_game(7, 4), new_game(7, 4)
    w1, w2, w3 = 49, 60, 75
    for m in (w1, w2, w3):
        play(a, m)
    for m in (w3, w2, w1):
        play(b, m)
    assert a.tobytes() == b.tobytes()


def test_grave_with_ref_zero_is_rave():
    counts = []
    for agent in (RAVE(sims=400), GRAVE(sims=400, ref=0)):
        setup_function()
        agent.choose(new_game(5, 2))
        counts.append(agent.root.N)
    assert (counts[0] == counts[1]).all()


def test_amaf_counts_each_code_once():
    W, N = np.zeros(10), np.zeros(10)
    update_amaf(W, N, np.array([1, 2, 1, 3], dtype=np.int16), 0, 4, 1.0)
    assert N.tolist() == [0, 1, 1, 1, 0, 0, 0, 0, 0, 0]
    assert (W == N).all()


def test_ppa_reinforces_the_winner():
    s = new_game(5, 2)
    policy = np.zeros(4 * nb_codes(5))
    moves, codes = policy_codes(s, False)
    played = np.array([moves[0]], dtype=np.int16)
    adapt(s.copy(), policy, False, played, 1, 0, 1.0)
    assert policy[codes[0]] > 0 and (policy[codes[1:]] < 0).all()
    assert abs(policy.sum()) < 1e-9


def test_tree_reuse_keeps_only_later_positions():
    agent, s = PUCT(sims=300, p_path=0.9, reuse=True), new_game(7, 4)
    play(s, agent.choose(s))
    play(s, agent.choose(s))                  # l'agent joue les deux camps
    before = agent.table[s.tobytes()].total
    agent.choose(s)
    assert before > 0 and agent.root.total == before + 300
    assert all(node.ply >= 2 for node in agent.table.values())
    agent.choose(new_game(5, 2))              # nouvelle partie : arbre neuf
    assert agent.root.total == 300


def test_distance_value_is_symmetric():
    s = new_game(7, 4)
    t = s.copy()
    t[4] = 1
    assert distance_value(s) > 0.5
    assert abs(distance_value(s) + distance_value(t) - 1) < 1e-9


def test_iterative_alphabeta_matches_fixed_depth_on_a_forced_win():
    s = new_game(5, 0)
    s[0], s[1] = 2 * 5 + 0, 1 * 5 + 4          # bleu à deux pas, rouge à trois
    agent = AlphaBeta(max_nodes=5000)
    assert agent.choose(s) == AlphaBeta(depth=3).choose(s) == 1 * 5 + 0


def test_learning_gradient_and_fit():
    from quoridor.apprentissage import fit, loss_and_gradient, self_play
    data = self_play((1, 100, None))
    X = np.concatenate([a for a, _ in data])
    y = np.concatenate([b for _, b in data])
    start = np.cumsum([0] + [len(b) for _, b in data[:-1]])
    w = np.random.normal(size=X.shape[1])
    _, g = loss_and_gradient(w, X, y, start)
    for i in range(len(w)):                   # gradient vérifié numériquement
        e = np.zeros(len(w))
        e[i] = 1e-5
        up, down = loss_and_gradient(w + e, X, y, start)[0], loss_and_gradient(w - e, X, y, start)[0]
        assert abs((up - down) / 2e-5 - g[i]) < 1e-4
    assert loss_and_gradient(fit(data, 300), X, y, start)[0] < loss_and_gradient(0 * w, X, y, start)[0]


def test_features_match_the_rules():
    s = new_game(7, 4)
    for move in legal_moves(s)[[0, 40, 60]]:
        play(s, move)
        moves = legal_moves(s)
        X, me = move_features(s, moves), int(s[4])
        for move, f in zip(moves, X):
            t = s.copy()
            play(t, move)
            assert f[0] - f[6] == path_length(s, me) - path_length(t, me)
            assert f[5] == path_length(t, 1 - me) - path_length(s, 1 - me)


def test_server():
    from app import app
    client = app.test_client()
    game = {"n": 7, "walls": 4, "moves": []}
    s = client.post("/api/state", json=game).get_json()
    assert s["pawns"] == [45, 3] and len(s["legal"]) == 75
    r = client.post("/api/think", json={**game, "agent": {"name": "PUCT", "sims": 200, "guided": 90}}).get_json()
    assert r["move"] in s["legal"] and r["candidates"][0]["move"] == r["move"]
    assert client.post("/api/state", json={**game, "moves": [0]}).status_code == 400
    assert client.post("/api/state", json={**game, "n": 6}).status_code == 400
    assert client.post("/api/think", json={**game, "agent": {"name": "x"}}).status_code == 400
