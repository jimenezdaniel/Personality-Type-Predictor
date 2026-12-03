# Personality Type Predictor

Dieses Projekt trainiert ein Machine-Learning-Modell, das anhand eines Textes einen der 16 MBTI-Persönlichkeitstypen vorhersagt. Die Daten werden im EDA-Notebook aufbereitet; das trainierte Modell wird über eine Streamlit-App genutzt.

## Project Structure

```text
Projekt/
├── app.py                    # Streamlit-App für Vorhersagen
├── eda.ipynb                 # Explorative Datenanalyse und Datenaufbereitung
├── modeling.ipynb            # Training, Tuning und MLflow-Logging
├── requirements.txt          # Python-Abhängigkeiten des Projekts
└── data/
    ├── data.csv              # Rohdaten
    └── codebook.txt          # Beschreibung der Rohdaten
```

## Setup

>⚠️ **Python-Version:** Das Projekt wurde mit Python 3.15 getestet und funktioniert. *Python 3.14 funktioniert nicht.*

Erstelle und aktiviere eine virtuelle Umgebung und installiere anschließend die Abhängigkeiten:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Ausführen

1. Führe `eda.ipynb` vollständig aus. Dabei wird `data/data_processed.csv` erzeugt.
2. Führe `modeling.ipynb` vollständig aus. Es trainiert und tuned Modelle und protokolliert die Runs in MLflow. Die Scoring-Strategie für die Validierung kann in der Variable `SCORING` geändert werden; als Default ist `f1_macro` festgelegt. MLflow verwendet den Tracking-Store `sqlite:///mlflow.db` und den Experimentnamen `Personality Type Prediction Model Tuning` (Defaultwert von `MLFLOW_EXP_NAME` im Notebook).
3. Starte aus dem Projektverzeichnis die MLflow UI:

   ```bash
   mlflow ui --backend-store-uri "sqlite:///mlflow.db" --port 5000
   ```

   Öffne [http://localhost:5000](http://localhost:5000) und wähle das Experimentnamen (s. `MLFLOW_EXP_NAME`). Vergleiche die Runs anhand der Validierungsmetriken  `cv_f1_macro_mean`, `cv_f1_macro_std`, `test_f1_macro` und `tuning_time_s` (mit `SCORING = 'f1_macro'`), die das Notebook für die Modellauswahl bzw. das Tuning festlegt.
4. Kopiere die Run-ID des ausgewählten Runs aus der UI und trage sie in die `RUN_ID`-Variable oben in `app.py` ein. Speichere die Datei.
5. Starte die App aus dem Projektverzeichnis:

   ```bash
   streamlit run app.py
   ```

   Öffne die lokale URL, die Streamlit im Terminal ausgibt.
