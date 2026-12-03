import mlflow
import pandas as pd
import streamlit as st

# --- Konfiguration -----------------------------------------------------------
MLFLOW_TRACKING_URI = "sqlite:///mlflow.db"
RUN_ID = "<Input your run ID here>"  # Run-ID aus MLflow-Logs
MODEL_NAME = "model"  # Artifact-Name aus log_model im Notebook

SCALE = {
    1: "Disagree",
    2: "Slightly disagree",
    3: "Neutral",
    4: "Slightly agree",
    5: "Agree",
}

# Aussagen aus codebook.txt
ITEMS = {
    "N1": "I get stressed out easily.",
    "N2": "I am relaxed most of the time.",
    "N3": "I worry about things.",
    "N4": "I seldom feel blue.",
    "N5": "I am easily disturbed.",
    "N6": "I get upset easily.",
    "N7": "I change my mood a lot.",
    "N8": "I have frequent mood swings.",
    "N9": "I get irritated easily.",
    "N10": "I often feel blue.",
    "E1": "I am the life of the party.",
    "E3": "I feel comfortable around people.",
    "E4": "I keep in the background.",
    "E5": "I start conversations.",
    "E7": "I talk to a lot of different people at parties.",
    "E9": "I don't mind being the center of attention.",
    "E10": "I am quiet around strangers.",
    "C4": "I make a mess of things.",
    "A4": "I sympathize with others' feelings.",
}

GENDERS = ["Male", "Female", "Other"]
HANDS = ["Right", "Left", "Both"]
AGE_MIN, AGE_MAX, AGE_DEFAULT = (
    10,
    100,
    30,
)


# Definitionen der Typen laut Codebook (OCEAN z-Scores)
TYPE_DESCRIPTIONS = {
    "Resilient": "Neuroticism below average (N < -0.5).",
    "Overcontroller": "Extraversion below average (E < -0.5) and Neuroticism above average (N > 0.5).",
    "Undercontroller": "Conscientiousness and Agreeableness below average (C < -0.2 and A < -0.2).",
    "Moderate": "None of the other patterns applies.",
}


mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)


# --- Modell laden ------------------------------------------------------------
@st.cache_resource  # Modell nur einmal laden, nicht bei jedem Klick
def load_model():
    return mlflow.sklearn.load_model(f"runs:/{RUN_ID}/{MODEL_NAME}")

# Title
st.set_page_config(page_title="Personality Type Predictor Project")
st.title("Personality Type Predictor Project")
st.write(
    "Rate how well each statement describes you. "
    "The model then predicts your personality type."
)

with st.spinner("Loading model..."):
    if RUN_ID.startswith("<"):
        st.error("Set `RUN_ID` in app.py to the run ID of your champion model.")
        st.stop()

    # model = mlflow.sklearn.load_model(f"runs:/{RUN_ID}/model")
    try:
        model = load_model()
    except Exception as e:
        st.error(
            f"Could not load the model from run `{RUN_ID}`.\n\n"
            "Check the run ID and start the app from the project root, "
            f"so that `{MLFLOW_TRACKING_URI}` and `mlruns/` are found.\n\n"
            f"Error: {e}"
        )
        st.stop()

# --- Formular ----------------------------------------------------------------
# st.form: Die App rechnet erst beim Klick auf den Button, nicht bei jeder Slider-Änderung
with st.form("questionnaire"):
    st.subheader("How well do these statements describe you?")
    st.caption(
        "⋯ 1 = Disagree ⋯ 2 = Slightly disagree ⋯ 3 = Neutral ⋯ 4 = Slightly agree ⋯ 5 = Agree ⋯"
    )

    answers = {}
    item_columns = st.columns(3)
    for index, (code, statement) in enumerate(ITEMS.items()):
        with item_columns[index % 3]:
            answers[code] = st.radio(
                statement,
                options=list(SCALE),
                # value=3,
                index=None,
                format_func=lambda v: f"{v} · {SCALE[v]}",
                key=code,
            )

    st.subheader("About you")
    demographic_columns = st.columns(3)
    with demographic_columns[0]:
        age = st.number_input(
            "Age", min_value=AGE_MIN, max_value=AGE_MAX, value=AGE_DEFAULT, step=1
        )
    with demographic_columns[1]:
        gender = st.selectbox("Gender", GENDERS)
    with demographic_columns[2]:
        hand = st.selectbox("Dominant hand", HANDS)

    submitted = st.form_submit_button("Predict personality type", type="primary")

# --- Vorhersage --------------------------------------------------------------
if submitted:
    user_input_df = pd.DataFrame(
        [{**answers, "age": int(age), "gender": gender, "hand": hand}]
    )

    # Spalten in der Reihenfolge, mit der das Modell trainiert wurde
    expected = list(getattr(model, "feature_names_in_", user_input_df.columns))
    missing = sorted(set(expected) - set(user_input_df.columns))
    if missing:
        st.error(f"The model expects columns that the form does not provide: {missing}")
        st.stop()
    user_input_df = user_input_df[expected]

    prediction = str(
        model.predict(user_input_df)[0]
    )  # Targets nicht kodiert: das Modell liefert den Typnamen

    st.subheader("Result")
    st.success(f"Predicted personality type: **{prediction}**")
    if prediction in TYPE_DESCRIPTIONS:
        st.caption(
            f"Personality profile according to the Big Five traits (OCEAN): {TYPE_DESCRIPTIONS[prediction]}"
        )

    if hasattr(model, "predict_proba"):
        proba = pd.DataFrame(
            {
                "Type": model.classes_,
                "Probability (%)": model.predict_proba(user_input_df)[0] * 100,
            }
        ).sort_values("Probability (%)", ascending=False)
        st.dataframe(
            proba,
            hide_index=True,
            column_config={
                "Probability (%)": st.column_config.ProgressColumn(
                    "Probability (%)", format="%.1f", min_value=0, max_value=100
                ),
            },
        )

    with st.expander("Model input"):
        st.dataframe(user_input_df, hide_index=True)

with st.expander("MLflow run ID"):
    st.caption(f"Model: runs:/{RUN_ID}/{MODEL_NAME}")