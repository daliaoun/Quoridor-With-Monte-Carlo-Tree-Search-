"""Dessine les figures du dossier resultats/ : python -m experiments.figures"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

OUT = Path(__file__).resolve().parent.parent / "resultats"
INK, SOFT, GRID = "#1c1c1a", "#6b6a64", "#e4e3dd"
COLOR = {"UCT": "#257de0", "PUCT": "#f47230", "GRAVE": "#00b894"}
plt.rcParams.update({"font.size": 11, "text.color": INK, "axes.labelcolor": SOFT,
                     "xtick.color": SOFT, "ytick.color": SOFT, "axes.edgecolor": GRID,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left",
                     "axes.titlesize": 12, "axes.titleweight": "bold", "savefig.dpi": 160})


def load(name):
    return json.loads((OUT / f"{name}.json").read_text(encoding="utf-8"))


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("resultats/" + name + ".png")


def percent_axis(ax):
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100], ["0 %", "25 %", "50 %", "75 %", "100 %"])
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def curves(ax, rows, key):
    """Une courbe par agent, avec l'intervalle de confiance à 95 %."""
    for name in dict.fromkeys(r["agent"] for r in rows):
        rs = [r for r in rows if r["agent"] == name]
        x = [r[key] for r in rs]
        ax.fill_between(x, [100 * r["low"] for r in rs], [100 * r["high"] for r in rs],
                        color=COLOR[name], alpha=0.14, lw=0)
        ax.plot(x, [100 * r["winrate"] for r in rs], "o-", color=COLOR[name], lw=2, ms=6,
                mec="white", label=name)


def bars(ax, rows, label=lambda r: r["agent"]):
    """Barres horizontales triées, avec intervalle de confiance."""
    rows = sorted(rows, key=lambda r: r["winrate"])
    w = np.array([100 * r["winrate"] for r in rows])
    err = np.maximum(0, [w - [100 * r["low"] for r in rows], [100 * r["high"] for r in rows] - w])
    ax.barh(range(len(rows)), w, height=0.6, color=COLOR["UCT"])
    ax.errorbar(w, range(len(rows)), xerr=err, fmt="none", ecolor=INK, elinewidth=1.2, capsize=3)
    for i, r in enumerate(rows):
        ax.text(100 * r["high"] + 2, i, f"{w[i]:.0f} %", va="center", color=INK,
                bbox={"fc": "white", "ec": "none", "pad": 1.5})
    ax.set_yticks(range(len(rows)), [label(r) for r in rows], color=INK)
    ax.set_xlim(0, 108)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.axvline(50, color=SOFT, lw=1, ls=(0, (4, 3)))
    ax.set_xlabel("Taux de victoire (%)")


def fig_playouts():
    rows = load("playouts")
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    curves(ax, [{**r, "p": 100 * r["p"]} for r in rows], "p")
    percent_axis(ax)
    ax.set_xlabel("Part des coups guidés dans les playouts (%)")
    ax.set_title("Victoires contre alpha-bêta (profondeur 2)")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.02, 0.62))
    save(fig, "1_playouts")


def fig_amaf():
    rows = load("amaf")
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9), gridspec_kw={"width_ratios": [1.15, 1, 1]})
    axes[0].errorbar([100 * r["p"] for r in rows], [r["corr"] for r in rows],
                     yerr=[r["err"] for r in rows], fmt="o-", color=COLOR["UCT"], lw=2, ms=6, capsize=3)
    axes[0].axhline(0, color=SOFT, lw=1)
    axes[0].grid(axis="y", color=GRID, lw=0.8)
    axes[0].set_xlabel("Part des coups guidés (%)")
    axes[0].set_title("Corrélation entre AMAF et valeur du coup")
    for ax, r in zip(axes[1:], (rows[0], rows[-1])):
        q, a, wall = np.array(r["example"]["q"]), np.array(r["example"]["amaf"]), np.array(r["example"]["wall"])
        ax.scatter(100 * a[wall], 100 * q[wall], s=34, color=COLOR["UCT"], ec="white", lw=0.8, label="mur")
        ax.scatter(100 * a[~wall], 100 * q[~wall], s=52, color=COLOR["PUCT"], ec="white", lw=0.8, marker="D",
                   label="déplacement")
        ax.set_xlabel("AMAF (%)")
        ax.set_ylabel("Vraie valeur (%)")
        ax.set_title(f"Une position, {100 * r['p']:.0f} % guidés")
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, fontsize=9, loc="best")
    fig.tight_layout()
    save(fig, "2_amaf")


def fig_sans_heuristique():
    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    bars(ax, load("sans_heuristique"))
    ax.set_title("Playouts sans connaissance du jeu : victoires contre UCT")
    save(fig, "3_sans_heuristique")


def ranking(rows):
    """Tableau croisé du tournoi, agents classés par score moyen."""
    names = list(dict.fromkeys([r["a"] for r in rows] + [r["b"] for r in rows]))
    M = np.full((len(names), len(names)), np.nan)
    for r in rows:
        i, j = names.index(r["a"]), names.index(r["b"])
        M[i, j], M[j, i] = r["winrate"], 1 - r["winrate"]
    order = np.argsort(-np.nanmean(M, axis=1))
    return [names[i] for i in order], M[np.ix_(order, order)]


def fig_tournoi():
    names, M = ranking(load("tournoi"))
    k = len(names)
    table = np.column_stack([M, np.nanmean(M, axis=1)])
    fig, ax = plt.subplots(figsize=(10.4, 6.2))
    cmap = LinearSegmentedColormap.from_list("d", ["#ec4647", "#efefef", "#257de0"])
    ax.imshow(np.where(np.isnan(table), 0.5, table), cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i in range(k):
        for j in range(k + 1):
            if not np.isnan(table[i, j]):
                x = table[i, j]
                ax.text(j, i, f"{100 * x:.0f}", ha="center", va="center", fontsize=10,
                        color="white" if abs(x - 0.5) > 0.36 else INK, weight="bold" if j == k else None)
    ax.set_xticks(range(k + 1), names + ["Moyenne"], rotation=35, ha="left", color=INK)
    ax.xaxis.tick_top()
    ax.set_yticks(range(k), names, color=INK)
    ax.tick_params(length=0)
    ax.set_xticks(np.arange(-0.5, k + 1), minor=True)
    ax.set_yticks(np.arange(-0.5, k), minor=True)
    ax.grid(which="minor", color="white", lw=2)
    ax.tick_params(which="minor", length=0)
    ax.spines[:].set_visible(False)
    ax.set_xlabel("Victoires de la ligne contre la colonne (%)")
    save(fig, "4_tournoi")


def fig_budget():
    rows = load("budget")
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    curves(ax, rows, "sims")
    percent_axis(ax)
    ax.set_xscale("log")
    ax.set_xticks([100, 300, 1000, 3000, 10000], ["100", "300", "1 000", "3 000", "10 000"])
    ax.minorticks_off()
    ax.set_xlabel("Simulations par coup")
    ax.set_title("Victoires contre alpha-bêta (profondeur 3)")
    ax.legend(frameon=False, loc="lower right")
    save(fig, "5_budget")


def fig_plateaux():
    rows = load("plateaux")
    x = np.arange(len(rows))
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.7))
    axes[0].bar(x, [r["moves"] for r in rows], width=0.6, color=COLOR["UCT"])
    axes[0].set_title("Coups possibles au départ")
    axes[1].bar(x, [r["plies"] for r in rows], width=0.6, color=COLOR["UCT"])
    axes[1].set_title("Longueur moyenne d'une partie (coups)")
    for ax, key in ((axes[0], "moves"), (axes[1], "plies")):
        for i, r in enumerate(rows):
            ax.text(i, r[key], f"{r[key]:.0f}", ha="center", va="bottom", color=INK, fontsize=10)
    for key, name, color in (("vs_uct", "contre UCT", COLOR["UCT"]), ("vs_ab", "contre alpha-bêta", COLOR["PUCT"])):
        d = 0.14 if key == "vs_ab" else -0.14
        w = np.array([100 * r[key]["winrate"] for r in rows])
        err = np.maximum(0, [w - [100 * r[key]["low"] for r in rows], [100 * r[key]["high"] for r in rows] - w])
        axes[2].errorbar(x + d, w, yerr=err, fmt="o", color=color, ms=7, capsize=2, label=name)
    percent_axis(axes[2])
    axes[2].set_title("Victoires de PUCT")
    axes[2].legend(frameon=False, loc="lower left")
    for ax in axes:
        ax.set_xticks(x, [f"{r['n']}×{r['n']}\n{r['walls']}" for r in rows])
        ax.set_xlabel("Plateau et murs par joueur")
    fig.tight_layout()
    save(fig, "6_plateaux")


def fig_temps():
    fig, ax = plt.subplots(figsize=(7.4, 3.4))
    bars(ax, load("temps"), lambda r: f"{r['agent']} ({r['sims_a']:,.0f} sim.)".replace(",", " "))
    ax.set_title("50 ms par coup : victoires contre alpha-bêta (profondeur 2)")
    save(fig, "7_temps")


def fig_grave():
    fig, ax = plt.subplots(figsize=(7.4, 3.9))
    bars(ax, load("grave"))
    ax.set_xlim(0, 65)
    ax.set_title("GRAVE avec playouts guidés : victoires contre alpha-bêta (profondeur 2)")
    save(fig, "8_grave")


def fig_ablation():
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    bars(ax, load("ablation"))
    ax.set_title("Ce que chaque ingrédient apporte, contre alpha-bêta (profondeur 3)")
    save(fig, "9_ablation")


def fig_appris():
    """À gauche : progrès par génération. À droite : autres plateaux."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    rows = load("generations")
    x = np.arange(len(rows))
    for key, name, color, d in (("vs_heuristique", "contre l'heuristique", COLOR["UCT"], -0.18),
                                ("vs_precedente", "contre la génération précédente", COLOR["PUCT"], 0.18)):
        w = np.array([100 * r[key]["winrate"] for r in rows])
        err = np.maximum(0, [w - [100 * r[key]["low"] for r in rows], [100 * r[key]["high"] for r in rows] - w])
        axes[0].bar(x + d, w, width=0.32, color=color, label=name)
        axes[0].errorbar(x + d, w, yerr=err, fmt="none", ecolor=INK, elinewidth=1.2, capsize=3)
        for i in range(len(rows)):
            axes[0].text(i + d, 4, f"{w[i]:.0f} %", ha="center", color="white", weight="bold")
    axes[0].set_xticks(x, [f"Génération {r['generation']}" for r in rows])
    axes[0].set_title("Politique apprise : progrès par génération")
    rows = load("appris")
    boards = list(dict.fromkeys((r["n"], r["walls"]) for r in rows))
    for sims, color, d in ((100, COLOR["GRAVE"], -0.12), (1000, COLOR["UCT"], 0.12)):
        rs = [r for r in rows if r["sims"] == sims]
        w = np.array([100 * r["winrate"] for r in rs])
        err = np.maximum(0, [w - [100 * r["low"] for r in rs], [100 * r["high"] for r in rs] - w])
        axes[1].errorbar(np.arange(len(rs)) + d, w, yerr=err, fmt="o", ms=8, capsize=3, color=color,
                         label=f"{sims:,} simulations".replace(",", " "))
    axes[1].set_xticks(range(len(boards)), [f"{n}×{n}, {m} murs" for n, m in boards])
    axes[1].set_xlim(-0.5, len(boards) - 0.5)
    axes[1].set_title("Contre l'heuristique, sur d'autres plateaux")
    for ax in axes:
        percent_axis(ax)
        ax.axhline(50, color=SOFT, lw=1, ls=(0, (4, 3)))
        ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
    save(fig, "10_politique_apprise")


def fig_alphabeta():
    rows = load("alphabeta")
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    names = {"PUCT": "PUCT", "PUCT appris": "UCT"}      # couleurs
    for agent, c in names.items():
        rs = [r for r in rows if r["agent"] == agent]
        x = [r["ms_b"] for r in rs]
        ax.fill_between(x, [100 * r["low"] for r in rs], [100 * r["high"] for r in rs],
                        color=COLOR[c], alpha=0.14, lw=0)
        ax.plot(x, [100 * r["winrate"] for r in rs], "o-", color=COLOR[c], lw=2, ms=6, mec="white", label=agent)
    percent_axis(ax)
    ax.set_xscale("log")
    ax.set_xlabel("Temps par coup d'alpha-bêta (ms, échelle log)")
    ax.axvline(np.mean([r["ms_a"] for r in rows]), color=SOFT, lw=1, ls=(0, (4, 3)))
    ax.text(np.mean([r["ms_a"] for r in rows]) * 1.05, 6, "temps de PUCT", color=SOFT)
    ax.set_title("Victoires de PUCT contre un alpha-bêta itératif")
    ax.legend(frameon=False, loc="lower left")
    save(fig, "11_alphabeta")


if __name__ == "__main__":
    for f in (fig_playouts, fig_amaf, fig_sans_heuristique, fig_tournoi, fig_budget,
              fig_plateaux, fig_temps, fig_grave, fig_ablation, fig_appris, fig_alphabeta):
        f()
