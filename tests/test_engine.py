"""Vérifie les règles du jeu, y compris contre une version naïve écrite à part."""
import random
from collections import deque

import numpy as np
import pytest

from quoridor.engine import (legal_moves, new_game, nb_codes, play, playout,
                             path_length, race_after, winner)


def h(n, r, c):
    return n * n + r * (n - 1) + c


def v(n, r, c):
    return n * n + (n - 1) ** 2 + r * (n - 1) + c


# --- version naïve des règles : lente, sans numba, écrite indépendamment ---

class Naive:
    def __init__(self, n, walls):
        self.n, self.pos = n, [(n - 1, n // 2), (0, n // 2)]
        self.left, self.turn, self.H, self.V = [walls, walls], 0, set(), set()

    def free(self, a, b):
        (r, c), (r2, c2) = a, b
        if not (0 <= r2 < self.n and 0 <= c2 < self.n):
            return False
        if c == c2:
            top = min(r, r2)
            return (top, c) not in self.H and (top, c - 1) not in self.H
        left = min(c, c2)
        return (r, left) not in self.V and (r - 1, left) not in self.V

    def reaches(self, p):
        goal = 0 if p == 0 else self.n - 1
        seen, todo = {self.pos[p]}, deque([(self.pos[p], 0)])
        while todo:
            (r, c), d = todo.popleft()
            if r == goal:
                return d
            for q in ((r+1, c), (r-1, c), (r, c+1), (r, c-1)):
                if q not in seen and self.free((r, c), q):
                    seen.add(q)
                    todo.append((q, d + 1))
        return -1

    def moves(self):
        n, me, op = self.n, self.pos[self.turn], self.pos[1 - self.turn]
        res = set()
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            a = (me[0] + dr, me[1] + dc)
            if not self.free(me, a):
                continue
            if a != op:
                res.add(a[0] * n + a[1])
                continue
            b = (a[0] + dr, a[1] + dc)
            if self.free(a, b):
                res.add(b[0] * n + b[1])
            else:
                for er, ec in ((dc, dr), (-dc, -dr)):
                    e = (a[0] + er, a[1] + ec)
                    if self.free(a, e):
                        res.add(e[0] * n + e[1])
        if self.left[self.turn]:
            for r in range(n - 1):
                for c in range(n - 1):
                    if (r, c) in self.H or (r, c) in self.V:
                        continue
                    if (r, c-1) not in self.H and (r, c+1) not in self.H:
                        self.H.add((r, c))
                        if self.reaches(0) >= 0 and self.reaches(1) >= 0:
                            res.add(h(n, r, c))
                        self.H.remove((r, c))
                    if (r-1, c) not in self.V and (r+1, c) not in self.V:
                        self.V.add((r, c))
                        if self.reaches(0) >= 0 and self.reaches(1) >= 0:
                            res.add(v(n, r, c))
                        self.V.remove((r, c))
        return res

    def play(self, move):
        n = self.n
        if move < n * n:
            self.pos[self.turn] = divmod(move, n)
        else:
            k = move - n * n
            walls = self.H
            if k >= (n - 1) ** 2:
                k -= (n - 1) ** 2
                walls = self.V
            walls.add(divmod(k, n - 1))
            self.left[self.turn] -= 1
        self.turn = 1 - self.turn


@pytest.mark.parametrize("n,walls", [(5, 3), (7, 4), (9, 10)])
def test_same_rules_as_naive_version(n, walls):
    rng = random.Random(n)
    for _ in range(40):
        s, ref = new_game(n, walls), Naive(n, walls)
        for _ in range(60):
            if winner(s) >= 0:
                break
            moves = [int(x) for x in legal_moves(s)]
            assert len(moves) == len(set(moves))
            assert set(moves) == ref.moves()
            assert (path_length(s, 0), path_length(s, 1)) == (ref.reaches(0), ref.reaches(1))
            move = rng.choice(moves)
            play(s, move)
            ref.play(move)


def test_first_position():
    s = new_game(7, 4)
    assert len(legal_moves(s)) == 3 + 72
    assert path_length(s, 0) == path_length(s, 1) == 6
    assert len(legal_moves(new_game(9, 10))) == 3 + 128


def test_straight_jump_and_diagonal_jump():
    s = new_game(7, 4)
    s[0], s[1] = 4 * 7 + 3, 3 * 7 + 3                  # pions face à face
    pawns = {int(x) for x in legal_moves(s) if x < 49}
    assert 2 * 7 + 3 in pawns and 3 * 7 + 3 not in pawns
    play(s, h(7, 2, 3))                                # mur derrière le joueur 1
    s[4] = 0
    pawns = {int(x) for x in legal_moves(s) if x < 49}
    assert 2 * 7 + 3 not in pawns
    assert {3 * 7 + 2, 3 * 7 + 4} <= pawns


def test_wall_cannot_lock_a_player():
    s = new_game(5, 4)
    for move in (h(5, 3, 0), h(5, 3, 2)):              # ligne du bas presque fermée
        play(s, move)
    assert v(5, 3, 3) not in legal_moves(s)            # fermerait le dernier passage
    assert v(5, 2, 3) in legal_moves(s)


def test_race_after_matches_playing_the_move():
    rng = random.Random(1)
    s = new_game(7, 4)
    for _ in range(12):
        moves = legal_moves(s)
        me = int(s[4])
        for move, value in zip(moves, race_after(s, moves)):
            t = s.copy()
            play(t, move)
            assert value == path_length(t, 1 - me) - path_length(t, me)
        play(s, rng.choice(list(moves)))
        if winner(s) >= 0:
            break


@pytest.mark.parametrize("p_path", [0.0, 0.8])
def test_playout_is_fair_and_finishes(p_path):
    played = np.empty(400, dtype=np.int16)
    results = [playout(new_game(7, 4), p_path, played, 0, 400)[0] for _ in range(4000)]
    assert 0.45 < np.mean(results) < 0.62              # léger avantage au premier joueur
