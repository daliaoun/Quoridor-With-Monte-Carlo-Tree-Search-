"""
Les algorithmes de recherche Monte Carlo comparés dans le projet.

    FlatMC             même nombre de playouts pour chaque coup
    UCB                bandit à la racine, sans arbre
    UCT                UCB appliqué dans tout l'arbre
    RAVE               UCT + statistiques AMAF (All Moves As First)
    GRAVE              RAVE avec les AMAF d'un ancêtre assez visité
    PUCT               exploration guidée par une politique a priori
    PUCTLearned        PUCT avec une politique a priori apprise (voir apprentissage.py)
    SequentialHalving  budget réparti par éliminations successives à la racine
    SHUSS              Sequential Halving + score AMAF pour les éliminations
    PPA, PPAF          UCT dont la politique de playout est apprise pendant la recherche

Références (cours et articles de Tristan Cazenave, tristancazenave.com) :
    Generalized Rapid Action Value Estimation, IJCAI 2015
    Playout Policy Adaptation with Move Features, TCS 2016
    Sequential Halving Using Scores, ACG 2021 (avec Nicolas Fabiano)

Convention : les résultats sont toujours stockés du point de vue du joueur 0
(1 victoire, 0 défaite). Pour le joueur 1, la valeur d'un coup est 1 - moyenne.
"""

import json
import math
import time
from pathlib import Path

import numpy as np
from numba import njit

from .engine import (adapt, legal_moves, move_features, nb_codes, path_length, play, playout,
                     playout_policy, race_after, winner)

MAX_PLAYED = 2000        # taille du tampon qui retient les coups d'une simulation


# ------------------------------------------------- formules (compilées, rapides)

@njit(cache=True)
def value(w, n, turn):
    """Taux de victoire vu par le joueur au trait."""
    q = w / n
    return q if turn == 0 else 1.0 - q


@njit(cache=True)
def best_ucb(W, N, total, turn, c):
    """argmax de  Q + c * sqrt(ln(total) / n).  Un coup jamais essayé passe d'abord."""
    best, arg = -1.0, 0
    log_total = math.log(total) if total > 0 else 0.0
    for i in range(len(N)):
        if N[i] == 0:
            return i
        score = value(W[i], N[i], turn) + c * math.sqrt(log_total / N[i])
        if score > best:
            best, arg = score, i
    return arg


@njit(cache=True)
def best_amaf(W, N, moves, WA, NA, total, turn, total_codes, bias, c):
    """
    argmax de  (1 - beta) * Q + beta * AMAF
    avec beta = nA / (nA + n + bias * nA * n).
    beta vaut 1 quand le coup n'a pas été essayé et tend vers 0 avec les visites.
    Avec c > 0 on ajoute un terme d'exploration, absent de RAVE et GRAVE.
    """
    best, arg = -1.0, 0
    log_total = math.log(total + 1)
    for i in range(len(N)):
        code = turn * total_codes + moves[i]
        n, na = N[i], NA[code]
        if na == 0 and n == 0:
            score = 10.0                       # aucune information : à essayer
        else:
            beta = na / (na + n + bias * na * n)
            q = value(W[i], n, turn) if n > 0 else 0.0
            amaf = value(WA[code], na, turn) if na > 0 else 0.0
            score = (1.0 - beta) * q + beta * amaf + c * math.sqrt(log_total / (n + 1))
        if score > best:
            best, arg = score, i
    return arg


@njit(cache=True)
def best_puct(W, N, prior, total, turn, c):
    """argmax de  Q + c * P * sqrt(total) / (1 + n).  Q = 0.5 si jamais essayé."""
    best, arg = -1.0, 0
    root = math.sqrt(total + 1)
    for i in range(len(N)):
        q = value(W[i], N[i], turn) if N[i] > 0 else 0.5
        score = q + c * prior[i] * root / (1 + N[i])
        if score > best:
            best, arg = score, i
    return arg


@njit(cache=True)
def distance_value(s):
    """
    Évaluation sans playout : probabilité de victoire du joueur 0 estimée par une
    sigmoïde de l'avance en nombre de pas (le trait vaut un demi-pas).
    """
    lead = path_length(s, 1) - path_length(s, 0) + (0.5 if s[4] == 0 else -0.5)
    return 1.0 / (1.0 + math.exp(-lead))


@njit(cache=True)
def update_amaf(WA, NA, played, start, end, result):
    """Ajoute les coups joués à partir de `start`, une seule fois par code."""
    seen = np.zeros(len(NA), dtype=np.bool_)
    for i in range(start, end):
        code = played[i]
        if not seen[code]:
            seen[code] = True
            NA[code] += 1
            WA[code] += result


# ------------------------------------------------------------------- noeuds

class Node:
    """Une position de l'arbre et les statistiques de ses coups."""

    def __init__(self, state):
        self.moves = np.random.permutation(legal_moves(state))
        self.turn = int(state[4])
        self.ply = int(state[5])
        self.total = 0                             # visites du noeud
        self.W = np.zeros(len(self.moves))         # somme des résultats par coup
        self.N = np.zeros(len(self.moves))         # visites par coup
        self.WA = self.NA = self.prior = None      # remplis par RAVE, GRAVE, PUCT


# ------------------------------------------------------------------- agents

class Agent:
    """Base commune : choisir un coup et garder une trace du raisonnement."""

    name = "Agent"

    def __init__(self, sims=1000, seconds=None, p_path=0.0, reuse=False):
        self.sims = sims              # budget en simulations ...
        self.seconds = seconds        # ... ou en secondes si `seconds` est donné
        self.p_path = p_path          # 0 : playouts aléatoires, > 0 : guidés
        self.reuse = reuse            # garder l'arbre d'un coup à l'autre
        self.table = {}
        self.report = {}

    def choose(self, state):
        start = time.perf_counter()
        self.table = self.still_useful(state) if self.reuse else {}
        self.max_depth = 0
        self.history = []
        self.played = np.empty(MAX_PLAYED, dtype=np.int16)
        self.max_plies = 6 * int(state[6]) ** 2
        root = Node(state)
        done = self.search(state, root, start)
        i = self.final_choice(root)
        self.root = root
        self.report = {"sims": done, "time": time.perf_counter() - start,
                       "nodes": len(self.table), "depth": self.max_depth}
        return int(root.moves[i])

    def still_useful(self, state):
        """
        Les noeuds de la recherche précédente encore valables. Si la position n'est
        pas dans l'arbre (nouvelle partie, coup imprévu), on repart de zéro.
        """
        if state.tobytes() not in self.table:
            return {}
        return {k: node for k, node in self.table.items() if node.ply >= state[5]}

    def budget_left(self, done, start):
        if self.seconds is None:
            return done < self.sims
        return time.perf_counter() - start < self.seconds

    def final_choice(self, root):
        """Le coup le plus visité (départage par le taux de victoire)."""
        wins = root.W if root.turn == 0 else root.N - root.W
        return int(np.argmax(root.N + wins / np.maximum(root.N, 1) * 0.5))

    def search(self, state, root, start):
        raise NotImplementedError

    def run_playout(self, state, nb_played=0):
        return playout(state, self.p_path, self.played, nb_played, self.max_plies)

    def playout_after(self, state, root, i):
        """Un playout qui commence par le i-ème coup de la racine."""
        s = state.copy()
        play(s, root.moves[i])
        result, _ = self.run_playout(s)
        root.W[i] += result
        root.N[i] += 1
        root.total += 1


class FlatMC(Agent):
    """Chaque coup reçoit le même nombre de playouts, on garde la meilleure moyenne."""

    name = "Flat MC"

    def search(self, state, root, start):
        done = 0
        while self.budget_left(done, start):
            self.playout_after(state, root, done % len(root.moves))
            done += 1
        return done

    def final_choice(self, root):
        q = root.W / np.maximum(root.N, 1)
        if root.turn == 1:
            q = 1 - q
        return int(np.argmax(np.where(root.N > 0, q, -1)))


class UCB(Agent):
    """Le même calcul que Flat MC, mais les bons coups reçoivent plus de playouts."""

    name = "UCB"

    def __init__(self, c=0.5, **kw):
        super().__init__(**kw)
        self.c = c

    def search(self, state, root, start):
        done = 0
        while self.budget_left(done, start):
            self.playout_after(state, root, best_ucb(root.W, root.N, root.total, root.turn, self.c))
            done += 1
        return done


class UCT(Agent):
    """
    Monte Carlo Tree Search classique. Une simulation :
      1. sélection : on descend dans l'arbre avec `select` ;
      2. expansion : la première position inconnue devient un noeud ;
      3. playout depuis cette position ;
      4. remontée du résultat dans tous les noeuds traversés.

    Les noeuds sont dans une table de transposition : poser le mur A puis le
    mur B, ou B puis A, mène au même noeud.
    """

    name = "UCT"
    use_amaf = False
    horizon = None            # nombre de coups comptés dans l'AMAF (None : tous)

    def __init__(self, c=0.5, **kw):
        super().__init__(**kw)
        self.c = c

    # --- ce que les variantes redéfinissent ---
    def select(self, node, path):
        return best_ucb(node.W, node.N, node.total, node.turn, self.c)

    def new_node(self, state):
        node = Node(state)
        if self.use_amaf:
            size = 2 * nb_codes(int(state[6]))
            node.WA, node.NA = np.zeros(size), np.zeros(size)
        return node

    # --- partie commune ---
    def search(self, state, root, start):
        known = self.table.get(state.tobytes()) or self.new_node(state)
        root.__dict__.update(known.__dict__)
        self.table[state.tobytes()] = root
        done = 0
        next_photo = 10
        while self.budget_left(done, start):
            self.simulate(state)
            done += 1
            if done >= next_photo:             # pour la courbe de l'interface
                self.history.append((done, root.N.copy()))
                next_photo = int(next_photo * 1.4) + 1
        return done

    def simulate(self, state, first=None):
        """Une simulation. `first` impose le premier coup (Sequential Halving)."""
        s = state.copy()
        path = []                              # (noeud, indice du coup choisi)
        total_codes = nb_codes(int(s[6]))
        while True:
            w = winner(s)
            if w >= 0:
                result, end = 1.0 - w, len(path)
                break
            key = s.tobytes()
            node = self.table.get(key)
            if node is None:
                self.table[key] = self.new_node(s)
                result, end = self.run_playout(s, len(path))
                break
            i = first if first is not None and not path else self.select(node, path)
            move = node.moves[i]
            self.played[len(path)] = node.turn * total_codes + move
            path.append((node, i))
            play(s, move)

        self.max_depth = max(self.max_depth, len(path))
        for depth, (node, i) in enumerate(path):
            node.total += 1
            node.N[i] += 1
            node.W[i] += result
            if self.use_amaf:
                last = end if self.horizon is None else min(end, depth + self.horizon)
                update_amaf(node.WA, node.NA, self.played, depth, last, result)


class RAVE(UCT):
    """
    Les statistiques AMAF comptent un coup joué n'importe quand dans la partie
    simulée comme s'il avait été joué tout de suite. Elles sont moins précises
    mais arrivent beaucoup plus vite que les vraies statistiques du coup.
    """

    name = "RAVE"
    use_amaf = True

    def __init__(self, bias=1e-3, horizon=None, c=0.0, **kw):
        super().__init__(c=c, **kw)
        self.bias = bias
        self.horizon = horizon

    def amaf_node(self, node, path):
        return node

    def select(self, node, path):
        ref = self.amaf_node(node, path)
        return best_amaf(node.W, node.N, node.moves, ref.WA, ref.NA,
                         node.total, node.turn, len(ref.NA) // 2, self.bias, self.c)


class GRAVE(RAVE):
    """
    Generalized RAVE (Cazenave, 2015). Un noeud peu visité a des AMAF peu
    fiables : on prend celles de l'ancêtre le plus proche qui a au moins
    `ref` visites. Avec ref = 0 on retrouve exactement RAVE.
    """

    name = "GRAVE"

    def __init__(self, ref=50, **kw):
        super().__init__(**kw)
        self.ref = ref

    def amaf_node(self, node, path):
        if node.total >= self.ref:
            return node
        for ancestor, _ in reversed(path):
            if ancestor.total >= self.ref:
                return ancestor
        return path[0][0] if path else node


WEIGHTS_FILE = Path(__file__).with_name("poids.json")


def load_weights():
    """Poids de la politique apprise par quoridor.apprentissage (None si absents)."""
    if not WEIGHTS_FILE.exists():
        return None
    return np.array(json.loads(WEIGHTS_FILE.read_text(encoding="utf-8"))["poids"])


class PUCT(UCT):
    """
    La formule d'AlphaZero, sans réseau de neurones. La politique a priori vient
    d'une heuristique : softmax de (distance adverse - ma distance) après le coup.
    """

    name = "PUCT"

    def __init__(self, c=3.0, temperature=0.25, leaf="playout", **kw):
        super().__init__(c=c, **kw)
        self.temperature = temperature
        self.leaf = leaf              # "playout" ou "distance" (évaluation sans playout)

    def run_playout(self, state, nb_played=0):
        if self.leaf == "distance" and winner(state) < 0:
            return distance_value(state), nb_played
        return super().run_playout(state, nb_played)

    def move_scores(self, state, moves):
        return race_after(state, moves) / self.temperature

    def new_node(self, state):
        node = Node(state)
        score = self.move_scores(state, node.moves)
        p = np.exp(score - score.max())
        node.prior = p / p.sum()
        return node

    def select(self, node, path):
        return best_puct(node.W, node.N, node.prior, node.total, node.turn, self.c)


class PUCTLearned(PUCT):
    """
    PUCT dont la politique a priori est apprise en jouant contre soi-même : un
    modèle linéaire imite la répartition des visites d'une recherche plus longue.
    """

    name = "PUCT appris"

    def __init__(self, c=5.0, weights=None, **kw):
        super().__init__(c=c, **kw)
        self.weights = load_weights() if weights is None else np.asarray(weights)

    def move_scores(self, state, moves):
        return move_features(state, moves) @ self.weights


class SequentialHalving(UCT):
    """
    À la racine : tous les coups reçoivent le même budget, on élimine la moitié
    la moins bonne, et on recommence avec les survivants. Sous la racine : UCT.
    Le budget doit être connu d'avance, donc toujours en simulations.
    """

    name = "Seq. Halving"

    def search(self, state, root, start):
        root.__dict__.update(self.new_node(state).__dict__)
        self.table[state.tobytes()] = root
        alive = np.arange(len(root.moves))
        rounds = max(1, math.ceil(math.log2(len(alive))))
        done = 0
        while len(alive) > 1 and done < self.sims:
            each = max(1, self.sims // (rounds * len(alive)))
            for _ in range(each):
                for i in alive:
                    if done < self.sims:
                        self.simulate(state, first=int(i))
                        done += 1
            order = np.argsort(-self.scores(root, alive), kind="stable")
            alive = alive[order[:(len(alive) + 1) // 2]]
            self.history.append((done, root.N.copy()))
        self.winner_index = int(alive[0])
        return done

    def scores(self, root, alive):
        """Taux de victoire des coups encore en course."""
        q = root.W[alive] / np.maximum(root.N[alive], 1)
        return q if root.turn == 0 else 1 - q

    def final_choice(self, root):
        return self.winner_index


class SHUSS(SequentialHalving):
    """
    Sequential Halving Using Scores : à la racine on élimine selon
    moyenne + k * AMAF / visites. L'AMAF compte beaucoup au début, puis s'efface.
    """

    name = "SHUSS"
    use_amaf = True

    def __init__(self, k=16.0, **kw):
        super().__init__(**kw)
        self.k = k

    def scores(self, root, alive):
        codes = root.turn * (len(root.NA) // 2) + root.moves[alive]
        amaf = root.WA[codes] / np.maximum(root.NA[codes], 1)
        if root.turn == 1:
            amaf = 1 - amaf
        return super().scores(root, alive) + self.k * amaf / np.maximum(root.N[alive], 1)


class PPA(UCT):
    """
    Playout Policy Adaptation : l'arbre est celui d'UCT, mais les playouts
    suivent une politique softmax dont les poids partent de zéro et sont
    renforcés après chaque playout en faveur des coups du gagnant.
    """

    name = "PPA"
    features = False

    def __init__(self, alpha=0.32, **kw):
        super().__init__(**kw)
        self.alpha = alpha

    def search(self, state, root, start):
        self.policy = np.zeros(4 * nb_codes(int(state[6])))    # remise à zéro à chaque coup
        self.root_state = state
        return super().search(state, root, start)

    def run_playout(self, state, nb_played=0):
        result, end = playout_policy(state, self.policy, self.features, self.played,
                                     nb_played, self.max_plies)
        if result != 0.5:
            adapt(self.root_state.copy(), self.policy, self.features, self.played, end,
                  0 if result == 1 else 1, self.alpha)
        return result, end


class PPAF(PPA):
    """PPA avec des caractéristiques de coups propres à Quoridor (voir policy_codes)."""

    name = "PPAF"
    features = True


# --------------------------------------------- adversaires sans Monte Carlo

class RandomAgent(Agent):
    name = "Aléatoire"

    def search(self, state, root, start):
        root.N[0] = 1                          # la liste est déjà mélangée
        return 0


class Greedy(Agent):
    """Regarde un seul coup : gagne si possible, sinon maximise (distance adverse - ma distance)."""

    name = "Glouton"

    def search(self, state, root, start):
        gain = race_after(state, root.moves)
        for i, move in enumerate(root.moves):
            if move < state[6] ** 2:
                after = state.copy()
                play(after, move)
                if winner(after) >= 0:
                    gain[i] = np.inf
        root.N[int(np.argmax(gain))] = 1
        return 0


@njit(cache=True)
def negamax(s, depth, alpha, beta, nodes, max_nodes):
    """Alpha-bêta classique, avec la même heuristique de distance."""
    nodes[0] += 1
    if winner(s) >= 0:
        return -1000.0 - depth                 # le joueur précédent vient de gagner
    if nodes[0] > max_nodes:
        return 0.0                             # budget épuisé : résultat ignoré
    moves = legal_moves(s)
    gains = race_after(s, moves)
    if depth == 1:
        for i in range(len(moves)):            # victoire immédiate
            if moves[i] < s[6] * s[6]:
                t = s.copy()
                play(t, moves[i])
                if winner(t) >= 0:
                    return 1000.0
        return gains.max()
    best = -1e9
    for i in np.argsort(-gains):
        t = s.copy()
        play(t, moves[i])
        best = max(best, -negamax(t, depth - 1, -beta, -alpha, nodes, max_nodes))
        alpha = max(alpha, best)
        if alpha >= beta:
            break
    return best


class AlphaBeta(Agent):
    """
    Référence hors Monte Carlo : alpha-bêta. Soit à profondeur fixe, soit en
    approfondissement itératif avec un budget de positions (`max_nodes`).
    """

    name = "Alpha-bêta"

    def __init__(self, depth=3, max_nodes=None, **kw):
        super().__init__(**kw)
        self.depth = depth
        self.max_nodes = max_nodes

    def search(self, state, root, start):
        limit = self.max_nodes or 10 ** 12
        order = np.argsort(-race_after(state, root.moves), kind="stable")
        nodes = np.zeros(1, dtype=np.int64)
        chosen = order[0]
        for depth in range(1, 30) if self.max_nodes else [self.depth]:
            best, scores = -1e9, np.full(len(order), -1e9)
            for i in order:
                t = state.copy()
                play(t, root.moves[i])
                if winner(t) >= 0:
                    scores[i] = 1e6
                elif depth == 1:
                    scores[i] = race_after(state, root.moves[i:i + 1])[0]
                else:
                    scores[i] = -negamax(t, depth - 1, -1e9, -best, nodes, limit)
                if nodes[0] > limit:
                    break
                best = max(best, scores[i])
            if nodes[0] > limit:               # itération incomplète : on garde la précédente
                break
            order = order[np.argsort(-scores[order], kind="stable")]
            chosen = order[0]
            self.max_depth = depth
            if abs(best) >= 900:               # victoire ou défaite prouvée
                break
        root.N[chosen] = 1
        return 0


AGENTS = {a.name: a for a in (FlatMC, UCB, UCT, RAVE, GRAVE, PUCT, SequentialHalving,
                              SHUSS, PPA, PPAF, PUCTLearned, AlphaBeta, Greedy, RandomAgent)}


def principal_variation(agent, state, length=6):
    """Suite de coups la plus visitée depuis la racine : ce que l'IA prévoit."""
    s, line = state.copy(), []
    for _ in range(length):
        node = agent.table.get(s.tobytes())
        if winner(s) >= 0 or node is None or node.total == 0:
            break
        move = int(node.moves[int(np.argmax(node.N))])
        line.append(move)
        play(s, move)
    return line
