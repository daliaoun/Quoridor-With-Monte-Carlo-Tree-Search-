# Quoridor et recherche Monte Carlo

Projet du cours de Monte Carlo Search. Skander Trigui et Mohamed Ali Aoun.

Une IA pour Quoridor fondée sur MCTS, une interface pour jouer et observer son
raisonnement, une comparaison de onze algorithmes Monte Carlo, et une version qui apprend en jouant
contre elle-même.

- **Rapport** : [`rapport/rapport.pdf`](rapport/rapport.pdf)
- **Notebook des résultats, déjà exécuté** : [`notebooks/resultats.ipynb`](notebooks/resultats.ipynb)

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
| `python -m pytest` | vérifie les règles et les algorithmes (59 tests) |
| `python -m experiments.run --rapide` | essai rapide des expériences |
| `python -m experiments.run` | toutes les expériences (environ 3 h sur 2 coeurs) |
| `python -m notebook notebooks/resultats.ipynb` | ouvre le notebook |
| `python -m experiments.figures` | redessine les figures |
| `python -m quoridor.apprentissage` | réapprend la politique (30 min environ sur 2 coeurs) |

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
| `quoridor/apprentissage.py`, `poids.json` | politique apprise par parties contre soi-même |
| `quoridor/arena.py` | parties et matchs en parallèle |
| `experiments/` | expériences et figures |
| `rapport/`, `notebooks/` | rapport PDF et notebook des résultats |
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
| PUCT | exploration guidée par une politique a priori (heuristique de distance) |
| PUCT appris | PUCT dont la politique a priori est apprise |
| Sequential Halving | élimine la moitié des coups à chaque tour, UCT en dessous |
| SHUSS | Sequential Halving dont les éliminations utilisent aussi l'AMAF |
| PPA | UCT dont la politique de playout est apprise pendant la recherche |
| PPAF | PPA avec des caractéristiques de coups propres à Quoridor |

Trois adversaires sans Monte Carlo servent de repères : aléatoire, glouton et alpha-bêta.

Trois idées propres à ce projet :

- **Playout guidé** : avec probabilité p, le pion avance sur son plus court chemin, sinon le
  coup est aléatoire.
- **A priori heuristique** : softmax de (distance de l'adversaire - ma distance) après le coup.
- **A priori appris** : PUCT joue contre lui-même, puis un modèle linéaire apprend à prédire la
  répartition des visites à partir de 14 caractéristiques simples d'un coup (pas gagnés, pas
  ajoutés à l'adversaire, distance du mur au pion, murs restants, etc.). C'est l'idée d'AlphaZero,
  sans réseau de neurones. Il n'y a aucune donnée extérieure : l'IA génère ses propres parties.

## Résultats

Sauf mention contraire : plateau 7 × 7, 4 murs, 1 000 simulations par coup, 90 % de coups guidés.
Chaque match compte de 100 à 300 parties. Deux coups sont tirés au hasard au début, et chaque
ouverture est jouée deux fois en échangeant les places. Les intervalles sont à 95 % : avec 100
parties la marge atteint 10 points, donc un petit écart ne prouve rien.

### 1. La politique apprise est la plus forte

![Tournoi](resultats/4_tournoi.png)

PUCT appris gagne 97 % de ses parties en moyenne, PUCT 88 %. Il y a environ 75 coups possibles par
tour : UCT doit les essayer tous au moins une fois dans chaque noeud, alors que PUCT se concentre
tout de suite sur les coups utiles. Avec des playouts guidés, aucun algorithme sans a priori ne fait
nettement mieux que le joueur glouton.

![Politique apprise](resultats/10_politique_apprise.png)

Chaque génération bat la précédente (71 %, 65 %, 65 %). La troisième bat l'heuristique dans 85 % des
parties, pour le même temps de calcul. Apprise uniquement en 7 × 7 avec 4 murs, elle reste meilleure
que l'heuristique en 5 × 5 (72 %) et en 9 × 9 (73 %), car ses caractéristiques ne dépendent pas de la
taille du plateau.

### 2. D'où vient la force de PUCT ?

![Ablation](resultats/9_ablation.png)

- L'heuristique seule, sans recherche, obtient 25 % contre alpha-bêta (profondeur 3). Avec la
  recherche, 80 %. La recherche apporte donc beaucoup.
- Sans a priori, PUCT retombe à 31 %. L'a priori est indispensable.
- Remplacer les playouts par une simple évaluation de distance ne change rien de mesurable (82 %).
  Avec un bon a priori, c'est l'arbre qui fait le travail, pas les playouts.
- Garder l'arbre d'un coup à l'autre donne 84 % : l'écart est dans la marge d'erreur.
- L'a priori appris, sans aucune recherche, atteint déjà 76 %, et 95 % avec la recherche.

### 3. Contre un alpha-bêta plus fort

![Alpha-bêta](resultats/11_alphabeta.png)

Alpha-bêta en approfondissement itératif reçoit de plus en plus de temps. À temps comparable (37 ms
par coup), PUCT gagne 74 % et PUCT appris 93 %. Quand alpha-bêta réfléchit environ trois fois plus
longtemps, ils gagnent encore 66 % et 89 %.

### 4. Le playout aléatoire ne marche pas à Quoridor

![Effet des playouts](resultats/1_playouts.png)

Avec des playouts aléatoires, UCT gagne moins de 1 % des parties contre alpha-bêta (profondeur 2).
Avec 90 % de coups guidés, il en gagne 35 %. Dans un playout aléatoire les pions errent (près de
130 coups en moyenne depuis la position de départ), donc le résultat dit peu de chose sur la position.

### 5. Pourquoi GRAVE échoue avec des playouts guidés

![Sans heuristique](resultats/3_sans_heuristique.png)

Avec des playouts aléatoires, GRAVE bat UCT (71 %), comme attendu. PPAF fait aussi bien (77 %), au
prix de simulations environ trois fois plus lentes. PPA seul n'apporte rien ici : le code « aller sur
la case e4 » ne dit pas si ce coup rapproche du but, la caractéristique ajoutée par PPAF le dit.

Avec des playouts guidés, tout s'inverse : GRAVE finit dernier du tournoi, à égalité avec RAVE.

![AMAF](resultats/2_amaf.png)

L'AMAF suppose qu'un coup vaut à peu près la même chose maintenant ou plus tard. Sa corrélation avec
la vraie valeur du coup (estimée par 1 000 playouts) passe de 0,71 avec des playouts aléatoires à
-0,19 avec 90 % de coups guidés. Notre première hypothèse : dans un playout guidé les pions font la
course, donc un mur posé tard fait perdre un tour et reçoit une mauvaise note, même s'il est
excellent tout de suite. Nous l'avons testée :

![GRAVE](resultats/8_grave.png)

- Ne compter dans l'AMAF que les 4 premiers coups : 10 % devient 18 %. L'hypothèse n'explique donc
  qu'une partie du problème.
- Ajouter un terme d'exploration, que GRAVE n'a pas : 20 %. Quand l'AMAF se trompe, plus rien
  n'oblige l'algorithme à vérifier les autres coups.
- Les deux ensemble : 46 %, au-dessus d'UCT (32 %). Il faut corriger les deux défauts à la fois.
- Directement contre UCT, avec des playouts guidés, GRAVE d'origine gagne 20 % et GRAVE réparé 62 %. À
  temps égal (30 ms par coup), le duel est trop serré pour conclure (46 %).
- Avec des playouts aléatoires, la même réparation fait chuter GRAVE de 71 % à 21 %. Le bon usage de
  l'AMAF dépend donc de la politique de playout.
- Changer `ref` ou le biais n'aide pas : ce n'est pas un mauvais réglage.

### 6. Budget de simulations

![Budget](resultats/5_budget.png)

PUCT avec 100 simulations (3 ms par coup) obtient 55 % contre alpha-bêta (profondeur 3). UCT n'atteint
que 46 % avec 10 000 simulations. Un bon a priori vaut plus que 100 fois plus de calcul.

### 7. Taille du plateau et nombre de murs

![Plateaux](resultats/6_plateaux.png)

Ces mesures utilisent PUCT avec l'heuristique.

- Ajouter des murs allonge les parties : de 18 coups (2 murs) à 51 coups (8 murs) en 7 × 7.
- L'avance de PUCT sur UCT est plus nette sur grand plateau : 79 à 88 % en 5 × 5, 98 à 100 % en 9 × 9.
- Sans mur, le jeu est une course dont l'issue dépend seulement de l'ouverture : 50 % partout.
- Plus il y a de murs, plus l'avantage sur alpha-bêta diminue : 88 % avec 2 murs, 65 % avec 8 murs en
  7 × 7, et 61 % en 9 × 9 avec 10 murs.

Le choix 7 × 7 avec 4 murs est un bon compromis : le jeu garde ses mécanismes et une partie dure
environ 29 coups.

### 8. À temps égal

![Temps](resultats/7_temps.png)

Avec 50 ms par coup, contre alpha-bêta (profondeur 2) : PUCT appris 98 %, PUCT 90 %, UCT 31 %,
GRAVE 6 %. Sans heuristique, aucun algorithme ne dépasse 1 %, même PPAF.

## Limites

- PUCT, le glouton et alpha-bêta partagent la même heuristique de distance. La politique apprise
  part de cette heuristique : elle l'améliore, elle ne part pas de zéro.
- Les adversaires sont nos propres programmes. Nous n'avons mesuré l'IA ni contre des joueurs
  confirmés ni contre d'autres programmes de Quoridor.
- PUCT, UCT et le biais de GRAVE ont été réglés sur 7 × 7 avec 4 murs, contre alpha-bêta
  profondeur 2. SHUSS et PPA n'ont pas été optimisés et pourraient faire un peu mieux.
- La correction de GRAVE (4 coups, c = 0,2) a été trouvée par quelques essais, puis confirmée sur
  300 nouvelles parties.
- Sequential Halving et SHUSS arrondissent le budget de chaque tour vers le bas et utilisent un peu
  moins de simulations que les autres (885 sur 1 000 à la position de départ).
- L'interface repart d'un arbre vide à chaque coup : le serveur ne garde pas de partie en mémoire.

Suite possible : remplacer le modèle linéaire par un réseau de neurones, et apprendre aussi
l'évaluation des positions.

## Références

- T. Cazenave, *Generalized Rapid Action Value Estimation*, IJCAI 2015.
- T. Cazenave, *Playout Policy Adaptation with Move Features*, Theoretical Computer Science, 2016.
- N. Fabiano et T. Cazenave, *Sequential Halving Using Scores*, Advances in Computer Games, 2021.
- S. Gelly et D. Silver, *Monte-Carlo tree search and rapid action value estimation in computer Go*,
  Artificial Intelligence, 2011.
- Page du cours : https://www.tristancazenave.com/MonteCarloSearch.html
