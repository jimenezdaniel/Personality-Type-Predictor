# Personality Type Predictor

Dieses Projekt trainiert ein Machine-Learning-Modell, das aus 19 Fragebogen-Items (IPIP Big Five, Skala 1–5) sowie Alter, Geschlecht und Händigkeit einen von vier Persönlichkeitstypen vorhersagt: Moderate, Resilient, Overcontroller oder Undercontroller. Details zu den Spalten stehen in `data/codebook.txt`.

Die Daten werden im EDA-Notebook aufbereitet. Das trainierte Modell wird über eine Streamlit-App zur Verfügung gestellt, sodass Nutzer Vorhersagen für neue Daten machen können.

## Projektstruktur

```text
Projekt/
├── app.py                    # Streamlit-App für Vorhersagen
├── eda.ipynb                 # Explorative Datenanalyse und Datenaufbereitung
├── modelling.ipynb           # Training, Tuning und MLflow-Logging
├── requirements.txt          # Python-Abhängigkeiten des Projekts
└── data/
    ├── data.csv              # Rohdaten
    ├── data_processed.csv    # bereinigte Daten
    └── codebook.txt          # Beschreibung der Rohdaten
```

## Setup

> ⚠️ **Python-Version:** Das Projekt wurde mit Python 3.15 getestet und funktioniert. *Python 3.14 funktioniert nicht.*

Erstelle und aktiviere eine virtuelle Umgebung und installiere anschließend die Abhängigkeiten:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Ausführen

Alle Befehle werden im Projektverzeichnis ausgeführt.

### 1. Daten aufbereiten

Führe `eda.ipynb` vollständig aus. Dabei wird `data/data_processed.csv` erzeugt.

### 2. Modelle trainieren

Führe `modelling.ipynb` vollständig aus. Es trainiert und tuned Modelle und protokolliert jeden Run in MLflow.

Oben im Notebook lassen sich diese Einstellungen ändern:

| Variable | Default | Bedeutung |
|---|---|---|
| `N_SPLITS` | `5` | Anzahl der Folds in der Cross-Validation |
| `RANDOM_STATE` | `42` | Zufallsstartwert für reproduzierbare Ergebnisse |
| `SCORING` | `f1_macro` | Metrik zur Bewertung der Modelle (z. B. auch `accuracy` oder `precision`) |
| `MAX_EVALS` | `30` | Maximale Anzahl der Hyperopt-Versuche je Modell |
| `N_MODELS_TO_TUNE` | `5` | Anzahl der Modelle, die getunt werden; es sind die besten aus dem Baseline-Vergleich |
| `MLFLOW_EXP_NAME` | `Personality Type Prediction Model Tuning` | Name des Experiments in MLflow |

MLflow speichert die Runs im Tracking-Store `sqlite:///mlflow.db`.

Welches Modell am besten abschneidet, hängt von manchen diesen Einstellungen ab. Der Champion wird deshalb nach jedem Lauf in MLflow neu ausgewählt (Schritt 4).

### 3. MLflow UI starten

```bash
mlflow ui --backend-store-uri "sqlite:///mlflow.db" --port 5000
```

Öffne [http://localhost:5000](http://localhost:5000) und wähle das Experiment (Name siehe `MLFLOW_EXP_NAME`).

### 4. Champion-Run auswählen

Vergleiche die Runs anhand dieser Metriken, die das Notebook für jeden Run loggt:

- `cv_f1_macro_mean`: Mittelwert aus der Cross-Validation
- `cv_f1_macro_std`: Streuung über die Folds
- `test_f1_macro`: Ergebnis auf dem Testset
- `tuning_time_s`: Dauer des Tunings

Die Namen gelten für `SCORING = 'f1_macro'`. Bei einer anderen Scoring-Strategie heißen die CV-Metriken entsprechend `cv_<SCORING>_mean` und `cv_<SCORING>_std`.

Kopiere die Run-ID des gewählten Runs, trage sie in `app.py` bei `RUN_ID` ein und speichere die Datei.

### 5. App starten

```bash
streamlit run app.py
```

Öffne die lokale URL, die Streamlit im Terminal ausgibt.
