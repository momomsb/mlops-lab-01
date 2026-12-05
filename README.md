# MLOps Lab 01 jusqu'au 4– Prédiction de churn

Pipeline MLOps minimal autour d'un modèle de prédiction de churn client : génération de données synthétiques, préparation, entraînement, évaluation, enregistrement avec un seuil de qualité (gate F1), service d'inférence via une API, suivi du drift et rollback.

Tout fonctionne en local, sans outil externe : le registre de modèles est un simple dossier de fichiers JSON.


## Fonctionnalités

- Génération d'un dataset synthétique reproductible (1 200 clients, graine fixe) avec cinq variables : `tenure_months`, `num_complaints`, `avg_session_minutes`, `plan_type`, `region`, et la cible `churn`.
- Nettoyage et contrôles qualité des données (schéma, taux de valeurs manquantes, types numériques).
- Entraînement d'une régression logistique scikit-learn (StandardScaler + OneHotEncoder) avec un découpage train / validation / test (60 / 15 / 25 %). Le seuil de décision est choisi sur le jeu de validation uniquement.
- Évaluation sur le jeu de test, avec vérification par empreinte SHA-256 que le modèle et les données correspondent bien au candidat entraîné.
- Enregistrement du modèle : il n'est promu que si son F1 atteint le seuil (0,70 par défaut) et dépasse la baseline « classe majoritaire ». Chaque run est historisé dans `registry/metadata.json`.
- API FastAPI avec `/health` et `/predict`, gestion d'un `request_id` (corps, en-tête `X-Request-ID` ou UUID généré) et journalisation de chaque prédiction en JSON.
- Détection simple de drift en comparant la moyenne des features reçues par l'API aux statistiques d'entraînement (score Z).
- Rollback vers un modèle précédemment accepté, ou vers un modèle précis.

## Technologies

- Python 3.12
- pandas, NumPy, scikit-learn, joblib
- FastAPI, Pydantic, Uvicorn

## Structure

```
src/
  generate_data.py   génère data/raw.csv
  prepare_data.py    nettoie et valide -> data/processed.csv
  train.py           entraîne le candidat et choisit le seuil
  evaluate.py        évalue le candidat sur le jeu de test -> reports/metrics.json
  register.py        applique le gate F1 et promeut le modèle
  rollback.py        réactive un modèle accepté
  api.py             API de prédiction
  monitor_drift.py   compare les requêtes récentes aux stats d'entraînement
  pipeline_utils.py  chemins et fonctions partagés
registry/            métadonnées, modèle courant, stats d'entraînement
reports/             métriques de la dernière évaluation
```

Les dossiers `data/`, `models/` et `logs/` sont générés par les scripts et ne sont pas versionnés.

## Installation

```bash
python -m venv venv_mlops
```

Activation sous Windows :

```bash
venv_mlops\Scripts\activate
```

Activation sous Linux / macOS :

```bash
source venv_mlops/bin/activate
```

Puis installation des dépendances :

```bash
pip install -r requirements.txt
```

## Exécution

Les commandes se lancent depuis la racine du projet, dans cet ordre :

```bash
python src/generate_data.py
python src/prepare_data.py
python src/train.py --version v1 --seed 42
python src/evaluate.py
python src/register.py --gate-f1 0.70
```

`register.py` renvoie un code de sortie 1 si le candidat est refusé ; dans ce cas, le modèle courant reste inchangé.

### Lancer l'API

```bash
uvicorn src.api:app --reload
```

Vérifier l'état du service :

```bash
curl http://127.0.0.1:8000/health
```

Faire une prédiction :

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -H "X-Request-ID: req-001" \
  -d '{"tenure_months": 6, "num_complaints": 3, "avg_session_minutes": 12.5, "plan_type": "basic", "region": "AF"}'
```

La réponse contient la prédiction (0 ou 1), la probabilité de churn, la latence, le modèle utilisé et le `request_id`. Chaque appel est ajouté à `logs/predictions.log`.

La documentation interactive de FastAPI est disponible sur `http://127.0.0.1:8000/docs`.

### Vérifier le drift

Après quelques appels à `/predict` :

```bash
python src/monitor_drift.py
```

Le script analyse les 200 dernières prédictions et signale une alerte pour chaque feature numérique dont le score Z dépasse 2,4. Si la variable d'environnement `MONITORING_TOKEN` est définie, il indique qu'une alerte pourrait être transmise à un outil externe (aucun envoi n'est réellement effectué).

### Rollback

Revenir au modèle accepté précédent :

```bash
python src/rollback.py
```

Ou activer un modèle précis enregistré dans `registry/metadata.json` :

```bash
python src/rollback.py --target churn_model_<run_id>.joblib
```

Le script vérifie l'empreinte du fichier, puis met à jour `models/model.joblib`, `registry/current_model.txt`, `registry/current_model.json` et `registry/train_stats.json`.

## Remarques

- L'API applique un seuil fixe de 0,5 pour la prédiction, et non le seuil optimisé sur la validation enregistré dans les métadonnées du modèle.
- Le monitoring de drift ne porte que sur les moyennes des trois variables numériques.
