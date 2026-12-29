# Quoridor et recherche Monte Carlo

Projet du cours de Monte Carlo Search. Skander Trigui et Mohamed Ali Aoun.

Une IA pour Quoridor fondée sur MCTS, une interface pour jouer et observer son
raisonnement, et une comparaison de dix algorithmes Monte Carlo.

![L'interface](resultats/interface.png)

## Installation et lancement

Python 3.10 ou plus récent. Sous Windows (PowerShell) :

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py
```

Puis ouvrir http://127.0.0.1:5000. Le premier lancement compile le moteur et prend
une minute environ, les suivants quelques secondes.

| Commande | Effet |
|---|---|
| `python app.py` | lance l'interface |
| `python -m pytest` | vérifie les règles et les algorithmes (51 tests) |
| `python -m experiments.run --rapide` | essai rapide des expériences |
| `python -m experiments.run` | toutes les expériences (environ 2 h sur 2 coeurs) |
| `python -m experiments.figures` | redessine les figures |

## Les trois modes de l'interface

- **Humain contre IA** : cliquer sur une case pour avancer, entre deux cases pour poser un mur.
- **IA contre IA** : deux algorithmes au choix, avec pause et coup par coup.
- **Comparer sur une série** : 40 parties à places échangées, avec intervalle de confiance.

Après chaque coup, l'interface montre les visites, le taux de victoire, la suite prévue
et la façon dont la recherche s'est concentrée. Un bouton demande à tous les
algorithmes ce qu'ils joueraient dans la même position.

## Organisation

| Fichier | Contenu |
|---|---|
| `quoridor/engine.py` | règles, plus courts chemins, playouts (compilés avec numba) |
| `quoridor/mcts.py` | les algorithmes |
| `quoridor/arena.py` | parties et matchs en parallèle |
| `experiments/` | expériences et figures |
| `app.py`, `web/index.html` | serveur et interface |

Un mur est illégal s'il enferme un joueur. Le vérifier demande un parcours en largeur par
joueur. Pour aller vite, on trace un plus court chemin par joueur : un mur qui ne coupe aucun
des deux est forcément légal, et seuls les autres sont vérifiés complètement. Les tests
comparent le résultat à une version naïve des règles, écrite séparément.

## Les algorithmes

| Nom | Idée |
|---|---|
| Flat MC | même nombre de playouts pour chaque coup |
| UCB | bandit à la racine, sans arbre |
| UCT | UCB dans tout l'arbre, avec table de transposition |
| RAVE | mélange la moyenne du coup et sa statistique AMAF |
| GRAVE | RAVE avec les AMAF d'un ancêtre assez visité |
| PUCT | exploration guidée par une politique a priori |
| Sequential Halving | élimine la moitié des coups à chaque tour, UCT en dessous |
| SHUSS | Sequential Halving dont les éliminations utilisent aussi l'AMAF |
| PPA | UCT dont la politique de playout est apprise pendant la recherche |
| PPAF | PPA avec des caractéristiques de coups propres à Quoridor |

Trois adversaires sans Monte Carlo servent de repères : aléatoire, glouton et alpha-bêta.

Deux apports propres à Quoridor :

- **Playout guidé** : avec probabilité p, le pion avance sur son plus court chemin, sinon le
  coup est aléatoire.
- **Politique a priori de PUCT** : softmax de (distance de l'adversaire - ma distance) après le
  coup. Il n'y a pas de réseau de neurones.

## Résultats

Sauf mention contraire : plateau 7 × 7, 4 murs, 1 000 simulations par coup, 90 % de coups guidés.
Chaque match compte 100 ou 200 parties. Deux coups sont tirés au hasard au début, et chaque
ouverture est jouée deux fois en échangeant les places. Les intervalles sont à 95 %.

### 1. Le playout aléatoire ne marche pas à Quoridor

![Effet des playouts](resultats/1_playouts.png)

Avec des playouts aléatoires, UCT gagne 1 % des parties contre alpha-bêta (profondeur 2). Avec
90 % de coups guidés, il en gagne 35 %. Dans un playout aléatoire les pions errent (136 coups en
moyenne depuis la position de départ), donc le résultat dit peu de chose sur la position.

### 2. Guider les playouts détruit l'information AMAF

![AMAF](resultats/2_amaf.png)

C'est le résultat le plus inattendu. Sans connaissance du jeu, GRAVE bat UCT (71 %, figure
suivante). Avec des playouts guidés, il devient le plus faible du tournoi avec RAVE.

L'AMAF suppose qu'un coup vaut à peu près la même chose maintenant ou plus tard. On l'a mesuré :
la corrélation entre l'AMAF d'un coup et sa vraie valeur (estimée par 1 000 playouts) passe de
0,71 avec des playouts aléatoires à -0,19 avec 90 % de coups guidés.

Notre interprétation : dans un playout guidé, les pions font la course. Un mur posé plus tard, au
hasard, fait perdre un tour, donc son AMAF est mauvaise même si ce mur est excellent tout de suite.
Changer le biais de RAVE ne suffit pas à corriger le problème (`resultats/reglages.json`).

### 3. Sans heuristique, PPAF et GRAVE sont les meilleurs

![Sans heuristique](resultats/3_sans_heuristique.png)

À simulations égales, PPAF gagne 77 % contre UCT. PPA seul n'apporte rien ici (51 %) : le code
« aller sur la case e4 » ne dit pas si ce coup rapproche du but. La caractéristique ajoutée par
PPAF le dit. En contrepartie, une simulation de PPAF coûte environ trois fois plus cher.

### 4. PUCT domine le tournoi

![Tournoi](resultats/4_tournoi.png)

PUCT gagne 95 % de ses parties en moyenne, et 80 % contre alpha-bêta (profondeur 3). Il y a environ
75 coups possibles par tour. UCT doit les essayer tous au moins une fois dans chaque noeud, alors
que PUCT se concentre tout de suite sur les coups utiles. Aucun autre algorithme Monte Carlo ne
dépasse nettement le joueur glouton.

### 5. Budget de simulations

![Budget](resultats/5_budget.png)

PUCT avec 100 simulations (4 ms par coup) obtient 65 % contre alpha-bêta. UCT n'atteint que 47 %
avec 10 000 simulations. Une bonne politique a priori vaut plus que 100 fois plus de calcul.

### 6. Taille du plateau et nombre de murs

![Plateaux](resultats/6_plateaux.png)

- Ajouter des murs allonge les parties : de 18 coups (2 murs) à 51 coups (8 murs) en 7 × 7.
- L'avance de PUCT sur UCT grandit avec le plateau : 79 à 88 % en 5 × 5, 98 à 100 % en 9 × 9.
- Sans mur, le jeu est une course dont l'issue dépend seulement de l'ouverture : 50 % partout.
- En 9 × 9 avec 10 murs, PUCT ne garde que 70 % contre alpha-bêta : 1 000 simulations deviennent
  peu pour 131 coups possibles.

Le choix 7 × 7 avec 4 murs est un bon compromis : le jeu garde ses mécanismes et une partie dure
environ 29 coups.

### 7. À temps égal

![Temps](resultats/7_temps.png)

Avec 50 ms par coup, le classement reste le même : PUCT 100 %, UCT 40 %, GRAVE 8 %. PPAF perd son
avantage car il fait moins de simulations.

## Limites

- PUCT, le glouton et alpha-bêta partagent la même heuristique de distance. Une partie de la force
  de PUCT vient de cette heuristique, pas seulement de la recherche.
- Les constantes de PUCT, d'UCT et le biais de GRAVE ont été réglés sur 7 × 7 avec 4 murs, contre
  alpha-bêta profondeur 2. Celles de SHUSS, de PPA et le paramètre `ref` de GRAVE n'ont pas été
  optimisés : ces algorithmes pourraient faire un peu mieux.
- Sequential Halving et SHUSS arrondissent le budget de chaque tour vers le bas et utilisent un peu
  moins de simulations que les autres (885 sur 1 000 à la position de départ).
- L'IA repart d'un arbre vide à chaque coup.

Suites possibles : réutiliser l'arbre d'un coup à l'autre, ou remplacer l'heuristique par un réseau
de neurones entraîné en jouant contre lui-même.

## Références

- T. Cazenave, *Generalized Rapid Action Value Estimation*, IJCAI 2015.
- T. Cazenave, *Playout Policy Adaptation with Move Features*, Theoretical Computer Science, 2016.
- N. Fabiano et T. Cazenave, *Sequential Halving Using Scores*, Advances in Computer Games, 2021.
- S. Gelly et D. Silver, *Monte-Carlo tree search and rapid action value estimation in computer Go*,
  Artificial Intelligence, 2011.
- Page du cours : https://www.tristancazenave.com/MonteCarloSearch.html
