"""Détecteur de langue fondé sur des chaînes de Markov de lettres (suite du TP2)."""

import unicodedata

import numpy as np

ALPHABET = " abcdefghijklmnopqrstuvwxyz"
POSITION = {lettre: i for i, lettre in enumerate(ALPHABET)}
N = len(ALPHABET)


def nettoyer(texte):
    """Garde seulement les lettres minuscules sans accent et des espaces simples."""
    texte = texte.lower().replace("œ", "oe").replace("æ", "ae").replace("ß", "ss")
    sans_accent = "".join(c for c in unicodedata.normalize("NFD", texte)
                          if unicodedata.category(c) != "Mn")
    lettres = "".join(c if c in POSITION else " " for c in sans_accent)
    return " ".join(lettres.split())


def en_nombres(texte):
    """Transforme un texte nettoyé en tableau de numéros de lettres."""
    return np.array([POSITION[c] for c in texte], dtype=int)


class ModeleLangue:
    """P[contexte, lettre] = probabilité de la lettre sachant les précédentes.

    ordre = 0 : pas de contexte (simples fréquences des lettres)
    ordre = 1 : la lettre précédente (matrice de transition 27 x 27 du TP2)
    ordre = 2 : les deux lettres précédentes
    alpha     : petit nombre ajouté à chaque compte, pour qu'aucune
                transition ne soit jugée totalement impossible (lissage)
    """

    def __init__(self, ordre=1, alpha=0.1):
        self.ordre = ordre
        self.alpha = alpha

    def _contextes_et_lettres(self, texte):
        # On ajoute des espaces au début : la première lettre a donc un contexte
        # (rien à la fin : un extrait peut être coupé au milieu d'un mot)
        codes = en_nombres(" " * self.ordre + texte)
        lettres = codes[self.ordre:]
        contextes = np.zeros(len(lettres), dtype=int)
        for k in range(self.ordre):
            contextes = contextes * N + codes[k:k + len(lettres)]
        return contextes, lettres

    def apprendre(self, texte):
        contextes, lettres = self._contextes_et_lettres(texte)
        self.comptes = np.zeros((N ** self.ordre, N))
        np.add.at(self.comptes, (contextes, lettres), 1)
        lisses = self.comptes + self.alpha
        self.P = lisses / lisses.sum(axis=1, keepdims=True)
        return self

    def cout(self, texte):
        """Entropie croisée : nombre moyen de bits par lettre pour coder le texte."""
        contextes, lettres = self._contextes_et_lettres(texte)
        return -np.log2(self.P[contextes, lettres]).mean()


def deviner(modeles, texte):
    """Renvoie la langue la moins chère en bits, et le coût pour chaque langue."""
    couts = {langue: modele.cout(texte) for langue, modele in modeles.items()}
    return min(couts, key=couts.get), couts


def marge(couts, vraie_langue):
    """Avance de la vraie langue sur la meilleure des autres, en bits par lettre.

    Positive : la langue est bien devinée. Négative : le détecteur se trompe.
    """
    autres = [c for langue, c in couts.items() if langue != vraie_langue]
    return min(autres) - couts[vraie_langue]


def stationnaire(P, tolerance=1e-12, maximum=1000):
    """Distribution stationnaire par puissance itérée. Renvoie (loi, écarts successifs)."""
    v = np.ones(P.shape[0]) / P.shape[0]
    ecarts = []
    for _ in range(maximum):
        suivant = v @ P
        ecarts.append(np.abs(suivant - v).max())
        v = suivant
        if ecarts[-1] < tolerance:
            break
    return v, ecarts


def decouper(texte, longueur, nombre, graine=0):
    """Tire des extraits au hasard, en commençant toujours au début d'un mot."""
    tirage = np.random.default_rng(graine)
    debuts = [i + 1 for i, c in enumerate(texte[:-longueur - 1]) if c == " "]
    return [texte[d:d + longueur].strip() for d in tirage.choice(debuts, nombre, replace=False)]


def reduire(modele, k, plancher=0.001):
    """Garde seulement les k plus grandes couches de la SVD de P (TP1).

    Renvoie le modèle réduit, la part d'énergie gardée et la part de cases
    devenues négatives. La SVD ignore que P contient des probabilités : on
    remonte donc les cases trop petites, puis on refait sommer les lignes à 1.
    """
    U, S, Vt = np.linalg.svd(modele.P, full_matrices=False)
    P_k = U[:, :k] @ np.diag(S[:k]) @ Vt[:k, :]
    energie = np.sum(S[:k] ** 2) / np.sum(S ** 2)
    negatives = np.mean(P_k < 0)

    reduit = ModeleLangue(modele.ordre, modele.alpha)
    P_k = np.maximum(P_k, plancher)
    reduit.P = P_k / P_k.sum(axis=1, keepdims=True)
    return reduit, energie, negatives
