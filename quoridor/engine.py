"""
Moteur de Quoridor (taille de plateau et nombre de murs libres).

L'état d'une partie est un simple tableau numpy d'entiers. Ce choix permet de
compiler les règles avec numba : un playout prend quelques microsecondes,
ce qui est indispensable pour faire des milliers de simulations par coup.

Contenu du tableau `s` :
    s[0], s[1]   case du pion du joueur 0 et du joueur 1 (case = ligne * n + colonne)
    s[2], s[3]   murs restants du joueur 0 et du joueur 1
    s[4]         joueur au trait (0 ou 1)
    s[5]         nombre de coups joués
    s[6]         taille n du plateau
    s[7 ...]     (n-1)*(n-1) emplacements de murs : 0 vide, 1 horizontal, 2 vertical
    ensuite      n*n*4 passages : 1 si on peut sortir de la case vers haut, bas, gauche, droite

Joueur 0 : part de la ligne du bas, doit atteindre la ligne 0 (en haut).
Joueur 1 : part de la ligne du haut, doit atteindre la ligne n-1 (en bas).

Un coup est un entier :
    0 .. n*n-1                déplacer le pion sur cette case
    n*n + r*(n-1) + c         mur horizontal sous les cases (r, c) et (r, c+1)
    n*n + (n-1)^2 + ...       mur vertical à droite des cases (r, c) et (r+1, c)
"""

import numpy as np
from numba import njit

HEADER = 7
UP, DOWN, LEFT, RIGHT = 0, 1, 2, 3


def new_game(n=7, walls=4):
    """Position de départ."""
    m = n - 1
    s = np.zeros(HEADER + m * m + n * n * 4, dtype=np.int16)
    s[0] = m * n + n // 2
    s[1] = n // 2
    s[2] = s[3] = walls
    s[6] = n
    passages = s[HEADER + m * m:].reshape(n, n, 4)
    passages[:] = 1
    passages[0, :, UP] = 0
    passages[m, :, DOWN] = 0
    passages[:, 0, LEFT] = 0
    passages[:, m, RIGHT] = 0
    return s


@njit(cache=True)
def nb_codes(n):
    """Nombre total de coups possibles à imaginer sur un plateau n x n."""
    return n * n + 2 * (n - 1) * (n - 1)


@njit(cache=True)
def step(cell, d, n):
    if d == UP:
        return cell - n
    if d == DOWN:
        return cell + n
    if d == LEFT:
        return cell - 1
    return cell + 1


@njit(cache=True)
def is_open(s, cell, d):
    n = s[6]
    return s[HEADER + (n - 1) * (n - 1) + cell * 4 + d] == 1


@njit(cache=True)
def winner(s):
    """0 ou 1 si un joueur a gagné, -1 sinon."""
    n = s[6]
    if s[0] < n:
        return 0
    if s[1] >= n * (n - 1):
        return 1
    return -1


# ----------------------------------------------------------------- distances

@njit(cache=True)
def distances(s, player, dist):
    """
    Parcours en largeur depuis la ligne d'arrivée du joueur.
    dist[case] = nombre de pas jusqu'au but (-1 si inaccessible).
    Les pions sont ignorés, comme dans la règle officielle.
    """
    n = s[6]
    queue = np.empty(n * n, dtype=np.int16)
    dist[:] = -1
    first = 0 if player == 0 else n * (n - 1)
    for i in range(n):
        dist[first + i] = 0
        queue[i] = first + i
    head, tail = 0, n
    while head < tail:
        cell = queue[head]
        head += 1
        for d in range(4):
            if is_open(s, cell, d):
                nxt = step(cell, d, n)
                if dist[nxt] < 0:
                    dist[nxt] = dist[cell] + 1
                    queue[tail] = nxt
                    tail += 1


@njit(cache=True)
def path_length(s, player):
    """Longueur du plus court chemin du joueur jusqu'à son but (-1 si bloqué)."""
    dist = np.empty(s[6] * s[6], dtype=np.int16)
    distances(s, player, dist)
    return dist[s[player]]


# --------------------------------------------------------------------- murs

@njit(cache=True)
def set_wall(s, move, value):
    """Pose (value=1) ou retire (value=0) un mur, sans toucher aux réserves."""
    n = s[6]
    m = n - 1
    k = move - n * n
    vertical = k >= m * m
    if vertical:
        k -= m * m
    r, c = k // m, k % m
    s[HEADER + k] = 0 if value == 0 else (2 if vertical else 1)
    base = HEADER + m * m
    a = r * n + c
    is_passage = 1 - value
    if vertical:
        b = a + n
        s[base + a * 4 + RIGHT] = is_passage
        s[base + (a + 1) * 4 + LEFT] = is_passage
        s[base + b * 4 + RIGHT] = is_passage
        s[base + (b + 1) * 4 + LEFT] = is_passage
    else:
        b = a + 1
        s[base + a * 4 + DOWN] = is_passage
        s[base + (a + n) * 4 + UP] = is_passage
        s[base + b * 4 + DOWN] = is_passage
        s[base + (b + n) * 4 + UP] = is_passage


@njit(cache=True)
def wall_fits(s, move):
    """Le mur ne croise et ne chevauche aucun mur déjà posé."""
    n = s[6]
    m = n - 1
    k = move - n * n
    kind = 1
    if k >= m * m:
        k -= m * m
        kind = 2
    r, c = k // m, k % m
    w = HEADER
    if s[w + k] != 0:
        return False
    if kind == 1:
        if c > 0 and s[w + k - 1] == 1:
            return False
        if c < m - 1 and s[w + k + 1] == 1:
            return False
    else:
        if r > 0 and s[w + k - m] == 2:
            return False
        if r < m - 1 and s[w + k + m] == 2:
            return False
    return True


@njit(cache=True)
def wall_leaves_paths(s, move):
    """Après la pose du mur, chaque joueur garde un chemin vers son but."""
    set_wall(s, move, 1)
    ok = path_length(s, 0) >= 0 and path_length(s, 1) >= 0
    set_wall(s, move, 0)
    return ok


@njit(cache=True)
def mark_shortest_path(s, player, dist, on_path):
    """
    Marque les passages utilisés par UN plus court chemin du joueur.
    on_path[case * 4 + direction] = True, dans les deux sens.
    """
    n = s[6]
    distances(s, player, dist)
    cell = s[player]
    while dist[cell] > 0:
        for d in range(4):
            if is_open(s, cell, d):
                nxt = step(cell, d, n)
                if dist[nxt] == dist[cell] - 1:
                    on_path[cell * 4 + d] = True
                    on_path[nxt * 4 + (d ^ 1)] = True
                    cell = nxt
                    break


@njit(cache=True)
def wall_cuts(n, move, on_path):
    """Le mur coupe-t-il un des passages marqués ?"""
    m = n - 1
    k = move - n * n
    if k >= m * m:
        k -= m * m
        a = (k // m) * n + k % m
        return on_path[a * 4 + RIGHT] or on_path[(a + n) * 4 + RIGHT]
    a = (k // m) * n + k % m
    return on_path[a * 4 + DOWN] or on_path[(a + 1) * 4 + DOWN]


# -------------------------------------------------------------------- coups

@njit(cache=True)
def pawn_moves(s, out):
    """Déplacements du pion, avec saut et saut en diagonale. Renvoie leur nombre."""
    n = s[6]
    me, opp = s[s[4]], s[1 - s[4]]
    count = 0
    for d in range(4):
        if not is_open(s, me, d):
            continue
        nxt = step(me, d, n)
        if nxt != opp:
            out[count] = nxt
            count += 1
        elif is_open(s, opp, d):          # saut tout droit
            out[count] = step(opp, d, n)
            count += 1
        else:                             # mur ou bord derrière : diagonales
            sides = (LEFT, RIGHT) if d < 2 else (UP, DOWN)
            for side in sides:
                if is_open(s, opp, side):
                    out[count] = step(opp, side, n)
                    count += 1
    return count


@njit(cache=True)
def legal_moves(s):
    """
    Tous les coups légaux.

    Vérifier qu'un mur n'enferme personne demande deux parcours en largeur.
    On évite la plupart de ces calculs : on trace un plus court chemin pour
    chaque joueur, et un mur qui ne coupe aucun des deux est forcément légal.
    """
    n = s[6]
    m = n - 1
    out = np.empty(nb_codes(n), dtype=np.int16)
    count = pawn_moves(s, out)
    if s[2 + s[4]] == 0:
        return out[:count].copy()

    dist = np.empty(n * n, dtype=np.int16)
    on_path = np.zeros(n * n * 4, dtype=np.bool_)
    mark_shortest_path(s, 0, dist, on_path)
    mark_shortest_path(s, 1, dist, on_path)
    for move in range(n * n, n * n + 2 * m * m):
        if wall_fits(s, move):
            if not wall_cuts(n, move, on_path) or wall_leaves_paths(s, move):
                out[count] = move
                count += 1
    return out[:count].copy()


@njit(cache=True)
def play(s, move):
    """Joue le coup sur place."""
    turn = s[4]
    if move < s[6] * s[6]:
        s[turn] = move
    else:
        set_wall(s, move, 1)
        s[2 + turn] -= 1
    s[4] = 1 - turn
    s[5] += 1


# ------------------------------------------------------------------ playouts

@njit(cache=True)
def seed(x):
    """Fixe la graine du générateur aléatoire utilisé par les playouts."""
    np.random.seed(x)


@njit(cache=True)
def random_move(s, buf):
    """
    Coup légal tiré uniformément. On tire parmi (déplacements + tous les murs)
    et on recommence si le mur n'est pas légal : le tirage reste uniforme et on
    évite de générer toute la liste.
    """
    n = s[6]
    k = pawn_moves(s, buf)
    nb_walls = 2 * (n - 1) * (n - 1) if s[2 + s[4]] > 0 else 0
    for _ in range(1000):
        i = np.random.randint(0, k + nb_walls)
        if i < k:
            return buf[i]
        move = n * n + i - k
        if wall_fits(s, move) and wall_leaves_paths(s, move):
            return np.int16(move)
    return buf[np.random.randint(0, k)]


@njit(cache=True)
def playout(s, p_path, played, nb_played, max_plies):
    """
    Joue la partie jusqu'au bout et renvoie (résultat, nombre de coups notés).
    Résultat du point de vue du joueur 0 : 1 victoire, 0 défaite.

    p_path = 0   : playout purement aléatoire.
    p_path = 0.8 : 80 % du temps le pion avance sur son plus court chemin,
                   20 % du temps le coup est aléatoire (playout guidé).

    `played` reçoit les coups joués (code + joueur), utilisés par RAVE et GRAVE.
    Si la partie dure trop, on tranche par la distance restante.
    """
    n = s[6]
    total = nb_codes(n)
    buf = np.empty(total, dtype=np.int16)
    dist = np.empty((2, n * n), dtype=np.int16)
    distances(s, 0, dist[0])
    distances(s, 1, dist[1])

    for _ in range(max_plies):
        w = winner(s)
        if w >= 0:
            return 1.0 - w, nb_played
        turn = s[4]
        move = np.int16(-1)
        if np.random.random() < p_path:
            k = pawn_moves(s, buf)
            best, ties = 10000, 0
            for i in range(k):
                d = dist[turn, buf[i]]
                if d < best:
                    best, ties = d, 1
                    move = buf[i]
                elif d == best:            # égalité : choix au hasard
                    ties += 1
                    if np.random.randint(0, ties) == 0:
                        move = buf[i]
        if move < 0:
            move = random_move(s, buf)
        if nb_played < len(played):
            played[nb_played] = turn * total + move
            nb_played += 1
        play(s, move)
        if move >= n * n:                  # un mur change les distances
            distances(s, 0, dist[0])
            distances(s, 1, dist[1])

    w = winner(s)
    if w >= 0:
        return 1.0 - w, nb_played
    d0, d1 = dist[0, s[0]], dist[1, s[1]]
    if d0 == d1:
        return 0.5, nb_played
    return (1.0 if d0 < d1 else 0.0), nb_played


# ---------------------------------------------- playouts adaptatifs (PPA, PPAF)

@njit(cache=True)
def policy_codes(s, features):
    """
    Coups légaux et leur code dans la table des poids de PPA.

    PPA  : un code par joueur et par coup.
    PPAF : le code contient en plus une caractéristique du coup (0 ou 1) :
             - déplacement : le pion se rapproche-t-il du but ?
             - mur : coupe-t-il le plus court chemin de l'adversaire sans couper le mien ?
    """
    n = s[6]
    turn = s[4]
    total = nb_codes(n)
    moves = legal_moves(s)
    codes = np.empty(len(moves), dtype=np.int64)
    mine = np.empty(n * n, dtype=np.int16)
    his = np.empty(n * n, dtype=np.int16)
    my_path = np.zeros(n * n * 4, dtype=np.bool_)
    his_path = np.zeros(n * n * 4, dtype=np.bool_)
    if features:
        mark_shortest_path(s, turn, mine, my_path)
        mark_shortest_path(s, 1 - turn, his, his_path)
    for i in range(len(moves)):
        move = moves[i]
        feature = False
        if features:
            if move < n * n:
                feature = mine[move] < mine[s[turn]]
            else:
                feature = wall_cuts(n, move, his_path) and not wall_cuts(n, move, my_path)
        codes[i] = 2 * (turn * total + move) + (1 if feature else 0)
    return moves, codes


@njit(cache=True)
def softmax(policy, codes):
    p = np.empty(len(codes))
    for i in range(len(codes)):
        p[i] = np.exp(policy[codes[i]])
    return p / p.sum()


@njit(cache=True)
def playout_policy(s, policy, features, played, nb_played, max_plies):
    """Playout où chaque coup est tiré avec une probabilité proportionnelle à exp(poids)."""
    total = nb_codes(s[6])
    for _ in range(max_plies):
        w = winner(s)
        if w >= 0:
            return 1.0 - w, nb_played
        moves, codes = policy_codes(s, features)
        p = softmax(policy, codes)
        u, i = np.random.random(), 0
        while i < len(p) - 1 and u > p[i]:
            u -= p[i]
            i += 1
        if nb_played < len(played):
            played[nb_played] = s[4] * total + moves[i]
            nb_played += 1
        play(s, moves[i])
    d0, d1 = path_length(s, 0), path_length(s, 1)
    if d0 == d1:
        return 0.5, nb_played
    return (1.0 if d0 < d1 else 0.0), nb_played


@njit(cache=True)
def adapt(s, policy, features, played, nb_played, who_won, alpha):
    """
    Apprentissage de PPA : on rejoue la partie depuis la racine et on augmente
    le poids des coups du gagnant, en diminuant celui des autres coups possibles.
    """
    total = nb_codes(s[6])
    old = policy.copy()
    for k in range(nb_played):
        move = played[k] % total
        if s[4] == who_won:
            moves, codes = policy_codes(s, features)
            p = softmax(old, codes)
            for i in range(len(moves)):
                policy[codes[i]] -= alpha * p[i]
                if moves[i] == move:
                    policy[codes[i]] += alpha
        play(s, move)


# --------------------------------------------------------------- heuristique

@njit(cache=True)
def race_after(s, moves):
    """
    Pour chaque coup : (distance de l'adversaire - ma distance) après ce coup.
    Plus la valeur est grande, plus le coup est bon pour le joueur au trait.
    Sert de politique a priori à PUCT et d'évaluation au joueur glouton.
    """
    n = s[6]
    turn = s[4]
    dist = np.empty((2, n * n), dtype=np.int16)
    on_path = np.zeros(n * n * 4, dtype=np.bool_)
    mark_shortest_path(s, 0, dist[0], on_path)
    mark_shortest_path(s, 1, dist[1], on_path)
    mine, his = dist[turn, s[turn]], dist[1 - turn, s[1 - turn]]
    out = np.empty(len(moves), dtype=np.float64)
    for i in range(len(moves)):
        move = moves[i]
        if move < n * n:
            out[i] = his - dist[turn, move]
        elif not wall_cuts(n, move, on_path):
            out[i] = his - mine            # le mur ne gêne personne
        else:
            set_wall(s, move, 1)
            out[i] = path_length(s, 1 - turn) - path_length(s, turn)
            set_wall(s, move, 0)
    return out


NB_FEATURES = 14

@njit(cache=True)
def move_features(s, moves):
    """
    Décrit chaque coup par quelques nombres simples, indépendants de la taille du
    plateau. Un modèle linéaire sur ces nombres donne la politique apprise.
    """
    n = s[6]
    m = n - 1
    turn = s[4]
    dist = np.empty((2, n * n), dtype=np.int16)
    on_path = np.zeros(n * n * 4, dtype=np.bool_)
    mark_shortest_path(s, 0, dist[0], on_path)
    mark_shortest_path(s, 1, dist[1], on_path)
    me, opp = s[turn], s[1 - turn]
    mine, his = dist[turn, me], dist[1 - turn, opp]
    lead = his - mine
    X = np.zeros((len(moves), NB_FEATURES))
    for i in range(len(moves)):
        move = moves[i]
        f = X[i]
        if move < n * n:
            after = dist[turn, move]
            f[0] = mine - after                       # pas gagnés
            f[1] = 1.0 if mine - after >= 2 else 0.0  # saut utile
            f[2] = 1.0 if after == 0 else 0.0         # victoire
            f[3] = 1.0 if mine - after > 0 and lead >= 0 else 0.0
            continue
        add_me, add_opp = 0, 0
        if wall_cuts(n, move, on_path):
            set_wall(s, move, 1)
            add_me = path_length(s, turn) - mine
            add_opp = path_length(s, 1 - turn) - his
            set_wall(s, move, 0)
        k = move - n * n
        vertical = k >= m * m
        if vertical:
            k -= m * m
        r, c = k // m, k % m
        f[4] = 1.0                                    # c'est un mur
        f[5] = add_opp                                # pas ajoutés à l'adversaire
        f[6] = add_me                                 # pas que je m'ajoute
        f[7] = 1.0 if add_opp >= 2 else 0.0
        f[8] = 1.0 if his <= 2 and add_opp > 0 else 0.0   # urgence
        f[9] = 1.0 / s[2 + turn]                      # il me reste peu de murs
        # distance entre le centre du mur et chaque pion
        gap_opp = abs(r + 0.5 - opp // n) + abs(c + 0.5 - opp % n)
        gap_me = abs(r + 0.5 - me // n) + abs(c + 0.5 - me % n)
        f[10] = 1.0 / (1.0 + gap_opp)
        f[11] = 1.0 / (1.0 + gap_me)
        # le mur prolonge un mur ou touche un bord
        if vertical:
            touch = r == 0 or r == m - 1 or s[HEADER + k - m] != 0 or s[HEADER + k + m] != 0
        else:
            touch = c == 0 or c == m - 1 or s[HEADER + k - 1] != 0 or s[HEADER + k + 1] != 0
        f[12] = 1.0 if touch else 0.0
        f[13] = 1.0 if lead > 0 else 0.0              # mur alors que je mène déjà
    return X


# ---------------------------------------------------------------- affichage

def move_name(move, n):
    """Nom lisible : e2 (pion), e2h (mur horizontal), e2v (mur vertical)."""
    m = n - 1
    if move < n * n:
        return "abcdefghijk"[move % n] + str(n - move // n)
    k = move - n * n
    kind = "h"
    if k >= m * m:
        k -= m * m
        kind = "v"
    return "abcdefghijk"[k % m] + str(n - k // m) + kind


def to_text(s):
    """Plateau en texte, pratique pour déboguer."""
    n = int(s[6])
    lines = []
    for r in range(n):
        row, under = "", ""
        for c in range(n):
            cell = r * n + c
            row += "0" if s[0] == cell else "1" if s[1] == cell else "."
            if c < n - 1:
                row += " " if is_open(s, cell, RIGHT) else "|"
            under += ("-" if r < n - 1 and not is_open(s, cell, DOWN) else " ") + " "
        lines += [row, under]
    return "\n".join(lines[:-1])
