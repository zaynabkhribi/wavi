# Wavi

*Your hands have a voice.*

Wavi reconnaît des signes isolés de la langue des signes américaine (ASL) à partir d'une webcam ou d'une vidéo, les affiche en texte, construit une phrase en anglais et la prononce sur demande.

## Fonctionnalités

- Flux caméra ou fichier vidéo
- Détection et suivi des mains et du haut du corps avec MediaPipe
- Reconnaissance d'un ensemble limité de 30 signes par un GRU bidirectionnel
- Phrase générée en local par Gemma 3 4B (Ollama), avec des règles en secours
- Bouton de lecture vocale
- Mode entraînement, historique, export TXT et SRT

## Installation (Windows, Python 3.11)

```powershell
git clone https://github.com/zaynabkhribi/wavi.git
cd wavi
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Modèles MediaPipe :

```powershell
curl.exe -L -o models\hand_landmarker.task https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
curl.exe -L -o models\pose_landmarker_lite.task https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task
```

Modèle de langage :

```powershell
winget install Ollama.Ollama
ollama pull gemma3:4b
```

Le classifieur entraîné (`models\sign_gru.pt`) et la liste des signes (`models\signs.json`) sont fournis dans le dépôt.

## Lancement

```powershell
streamlit run app.py
```

1. Cadrez la tête, les épaules et les mains.
2. Commencez les mains baissées, faites un signe, puis baissez la main.
3. Attendez environ 3 secondes pour obtenir la phrase.
4. Cliquez sur "Speak" pour l'entendre.

Liste des signes reconnus :

```powershell
python -c "import json; print(', '.join(json.load(open('models/signs.json'))))"
```

## Signes reconnus

apple, bad, bed, book, bye, car, cat, dad, dog, drink, fine, food, go, happy, hello, home, hungry, look, milk, mom, no, please, sad, sleep, thankyou, wait, water, where, who, yes

La liste contient aussi la classe "rien" (aucun signe).

## Fonctionnement

```text
Vidéo -> MediaPipe -> 136 valeurs par image -> segmentation
      -> GRU (30 pas de temps) -> mots -> Gemma 3 4B -> texte et voix
```

| Fichier | Rôle |
| --- | --- |
| `app.py` | Interface Streamlit |
| `src/config.py` | Constantes et liste des signes |
| `src/landmarks.py` | Détection et suivi |
| `src/features.py` | Normalisation et rééchantillonnage |
| `src/model.py` | Réseau GRU |
| `src/engine.py` | Segmentation et logique |
| `src/sentence.py` | Construction de la phrase |
| `notebooks/` | Conversion des données et entraînement sur Kaggle |
| `tests/` | Tests unitaires |

## Données et entraînement

Données : compétition Kaggle [Google Isolated Sign Language Recognition](https://www.kaggle.com/competitions/asl-signs), environ 94 000 séquences de points MediaPipe, 250 signes, 21 signeurs. Consultez et respectez les conditions de la compétition avant toute réutilisation.

Pour reproduire l'entraînement, exécutez le notebook du dossier `notebooks/` sur Kaggle avec un GPU, puis copiez `sign_gru.pt` et `signs.json` dans `models/`. Le découpage se fait par signeur : 3 pour le test, 3 pour la validation, les autres pour l'entraînement.

## Résultats

| Évaluation | 250 signes (essai) | 30 signes (version retenue) |
| --- | --- | --- |
| Test Kaggle, 3 signeurs jamais vus | 0,677 | 0,870 |
| Webcam, premier choix | 13 / 30 | 24 / 30 |
| Webcam, parmi les 3 premiers | 22 / 30 | 28 / 30 |

Le test webcam porte sur 10 signes, 3 clips chacun, filmés par une seule personne. Ces clips n'ont pas servi à l'entraînement. Une partie du gain vient du nombre réduit de choix possibles.

## Tests

```powershell
python -m pytest
```

## Limites

- Signes isolés uniquement, avec retour au repos entre deux signes
- Expressions du visage non prises en compte
- La classe "rien" n'a aucun exemple d'entraînement : un geste quelconque peut produire un mot
- La phrase générée peut interpréter ou ajouter des éléments
- Peu de tests en conditions réelles

## Confidentialité

L'application traite la vidéo sur l'ordinateur, sans l'envoyer à un service distant pour la reconnaissance. La voix utilise la synthèse du navigateur, qui peut dépendre d'un service en ligne selon la voix choisie. Les vidéos de personnes ne sont pas versionnées.

## Auteure

Zaynab KHRIBI