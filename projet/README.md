# Un détecteur de langue se trompe-t-il quand on parle coiffure ?

En français, on demande un *brushing*. En anglais, on dit *balayage*. Ces mots empruntés suffisent-ils à tromper un programme qui reconnaît les langues ?

## Ce que fait le projet

1. Pour cinq langues (français, anglais, espagnol, italien, allemand), il construit une matrice de transition entre lettres.
2. Il attribue un texte à la langue qui demande le moins de bits par lettre (entropie croisée).
3. Il compare 30 paires de phrases de coiffure, avec et sans mot emprunté.
4. Il simplifie les matrices avec la SVD et mesure ce qu'on perd.

## Lancer le projet

```
cd projet
pip install -r requirements.txt
jupyter notebook projet.ipynb
```

Puis **Run**, **Run All Cells**. Il faut moins d'une minute.

## Ce qu'on doit observer

| Mesure | Résultat |
|---|---|
| Bits par lettre : hasard, puis 0, 1 et 2 lettres de mémoire | 4,755, puis 4,011, 3,183 et 2,576 |
| Bonnes réponses sur 50 lettres (ordre 1) | environ 99 % |
| Phrases de coiffure sans emprunt | aucune erreur sur 30 |
| Phrases françaises avec emprunt (ordre 1) | 3 erreurs sur 15 |
| Phrases anglaises avec emprunt (ordre 1) | aucune erreur sur 15 |
| Phrases françaises avec emprunt (ordre 2) | 1 erreur sur 15 |
| SVD, ordre 1, 5 couches | 89 % de l'énergie, mais 71 % de bonnes réponses (89 % sans réduction) |
| SVD, ordre 2, 10 couches | 38 % de la place, 94 % de bonnes réponses (97 % sans réduction) |

Un mot emprunté peut donc tromper le détecteur, surtout en français et avec peu de mémoire.

## Notions du module utilisées

- **SVD et rang faible**  : pour simplifier la matrice d'une langue (partie 8 du carnet).
- **Matrice de transition et modèle de langue**  : une matrice par langue.
- **Entropie**  : pour comparer les modèles et choisir la langue.
- **Puissance itérée et distribution stationnaire** : avec un ajout, la vitesse de convergence comparée à la deuxième valeur propre.
- **Comparaison avec une bibliothèque** : scikit-learn. Elle a permis de trouver une erreur dans la première version (partie 5 du carnet).

## Fichiers

- `projet.ipynb` : l'étude complète, avec les graphiques et les conclusions
- `detecteur.py` : le modèle
- `donnees/general/` : textes pour apprendre, régler et tester
- `donnees/coiffure/phrases.csv` : les 30 paires de phrases

## Données

Les textes généraux sont des extraits du corpus Europarl (débats du Parlement européen, Philipp Koehn), dans la version distribuée avec NLTK. Les phrases de coiffure ont été écrites pour ce projet : ce ne sont pas de vrais messages de clients.

## Usage de l'intelligence artificielle

J'ai utilisé Claude (Anthropic) pour ce projet, comme assistant de programmation.

- **Mes choix :** le thème de la coiffure, l'ajout de la SVD pour relier le projet au TP1, et la partie 10 avec mes propres phrases.
- **Ce que Claude a fait :** proposer la question, écrire le code et les phrases de test, et rédiger une première version des textes.

Ce que j'ai vérifié et fait moi-même :

- J'ai installé et lancé le projet sur mon ordinateur, et j'ai retrouvé les mêmes résultats.
- J'ai testé le détecteur avec mes propres phrases de salon (partie 10).
- Je me suis fait expliquer le code et les résultats, et je les ai relus pour les comprendre.
