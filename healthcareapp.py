# healthcareapp.py
import streamlit as st

# ---- do not put any st.* before this line ----
st.set_page_config(page_title="Quality Prediction + EDA", page_icon="🩺", layout="centered")
# ------------------------------------------------

import pickle
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from io import StringIO

# ----------------- Utilities -----------------
@st.cache_data
def load_csv(path="Quality.csv"):
    df = pd.read_csv(path)
    return df

@st.cache_resource
def load_model(path="model_A.pkl"):
    with open(path, "rb") as f:
        saved = pickle.load(f)
    return saved["model"], saved["features"]

# ----------------- EDA page -----------------
def eda_page(df: pd.DataFrame):
    st.header("Exploratory Data Analysis (EDA)")
    st.markdown(
        "Visualise les variables, scatter plots, et la matrice de corrélation. "
        "Assure-toi que `Quality.csv` est dans le même dossier que l'application."
    )

    st.subheader("Aperçu des données")
    st.write(f"Dimensions : {df.shape[0]} lignes x {df.shape[1]} colonnes")
    if st.checkbox("Afficher les 10 premières lignes"):
        st.dataframe(df.head(10), use_container_width=True)

    st.subheader("Statistiques descriptives")
    st.dataframe(df.describe(include="all").T, use_container_width=True)

    st.subheader("Scatter plot personnalisé")
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if len(numeric_cols) < 2:
        st.info("Il n'y a pas assez de variables numériques pour tracer un scatter.")
    else:
        col_x = st.selectbox("X", numeric_cols, index=1 if len(numeric_cols)>1 else 0)
        col_y = st.selectbox("Y", numeric_cols, index=2 if len(numeric_cols)>2 else 0)
        add_trend = st.checkbox("Ajouter droite de tendance (régression linéaire)")
        jitter = st.checkbox("Appliquer léger jitter (utile si données discrètes)")
        fig, ax = plt.subplots()
        x = df[col_x].values
        y = df[col_y].values
        if jitter:
            x = x + np.random.normal(scale=0.01 * (np.nanstd(x) or 1), size=x.shape)
            y = y + np.random.normal(scale=0.01 * (np.nanstd(y) or 1), size=y.shape)
        ax.scatter(x, y, alpha=0.7)
        ax.set_xlabel(col_x)
        ax.set_ylabel(col_y)
        ax.set_title(f"Scatter: {col_x} vs {col_y}")
        if add_trend:
            # fit linear regression
            mask = ~np.isnan(x) & ~np.isnan(y)
            if mask.sum() > 1:
                coef = np.polyfit(x[mask], y[mask], 1)
                poly = np.poly1d(coef)
                xs = np.linspace(np.nanmin(x[mask]), np.nanmax(x[mask]), 100)
                ax.plot(xs, poly(xs), linestyle="--")
        st.pyplot(fig)

    st.subheader("Matrice de corrélation")
    corr_method = st.selectbox("Méthode de corrélation", ["pearson", "spearman", "kendall"])
    corr = df.select_dtypes(include=[np.number]).corr(method=corr_method)
    fig2, ax2 = plt.subplots(figsize=(7, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="vlag", center=0, ax=ax2)
    ax2.set_title(f"Matrice de corrélation ({corr_method})")
    st.pyplot(fig2)

    st.subheader("Scatter matrix (pairwise)")
    if st.button("Générer scatter matrix"):
        from pandas.plotting import scatter_matrix
        nums = df.select_dtypes(include=[np.number]).columns
        if len(nums) > 1:
            fig3 = plt.figure(figsize=(9, 9))
            scatter_matrix(df[nums], alpha=0.6, diagonal="kde", figsize=(9, 9))
            st.pyplot(fig3)
        else:
            st.info("Pas assez de variables numériques pour une scatter matrix.")

    st.subheader("Télécharger un extrait nettoyé")
    if st.button("Télécharger CSV des colonnes numériques"):
        buf = StringIO()
        df.select_dtypes(include=[np.number]).to_csv(buf, index=False)
        st.download_button("Télécharger", data=buf.getvalue(), file_name="quality_numeric.csv", mime="text/csv")


# ----------------- Prediction page -----------------
def prediction_page():
    st.header("🩺 Quality Prediction App (Logistic Regression)")
    st.markdown("Prédit *PoorCare* à partir de variables cliniques.")

    # Load model and features AFTER set_page_config (cached resource)
    try:
        model_A, feature_cols = load_model()
    except FileNotFoundError:
        st.error("Fichier model_A.pkl introuvable. Place-le dans le même dossier que l'app.")
        return

    st.sidebar.header("Entrées")
    ERVisits = st.sidebar.slider("ERVisits", 0, 20, 1)
    OfficeVisits = st.sidebar.slider("OfficeVisits", 0, 60, 13)
    Narcotics = st.sidebar.slider("Narcotics", 0, 100, 4)
    ProviderCount = st.sidebar.slider("ProviderCount", 1, 120, 23)
    NumberClaims = st.sidebar.slider("NumberClaims", 0, 400, 43)
    StartedOnCombination = st.sidebar.selectbox("StartedOnCombination", [0, 1], index=1)

    user_input = pd.DataFrame(
        {
            "ERVisits": [ERVisits],
            "OfficeVisits": [OfficeVisits],
            "Narcotics": [Narcotics],
            "ProviderCount": [ProviderCount],
            "NumberClaims": [NumberClaims],
            "StartedOnCombination": [int(StartedOnCombination)],
        }
    )
    # aligner colonnes si feature_cols disponibles
    if set(feature_cols).issubset(set(user_input.columns)):
        user_input = user_input[feature_cols]

    st.subheader("Tes entrées")
    st.dataframe(user_input, use_container_width=True)

    st.divider()
    st.subheader("Prédiction")

    threshold = st.slider("Seuil de décision", 0.0, 1.0, 0.5, 0.01)

    if st.button("Predict"):
        proba = float(model_A.predict_proba(user_input)[0, 1])
        y_pred = int(proba >= threshold)

        st.success(f"Probabilité de PoorCare = {proba:.3f} (seuil {threshold:.2f})")
        if y_pred == 1:
            st.markdown(
                """
                <div style="background-color:#27AE60;padding:12px;border-radius:12px;">
                  <h4 style="color:white;margin:0;">Prédiction: 1 (risque élevé)</h4>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.write("Le modèle estime un **risque élevé** de *PoorCare*.")
        else:
            st.markdown(
                """
                <div style="background-color:#2980B9;padding:12px;border-radius:12px;">
                  <h4 style="color:white;margin:0;">Prédiction: 0 (risque faible)</h4>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.write("Le modèle estime un **risque faible** de *PoorCare*.")

        with st.expander("Détails techniques"):
            st.write(
                "- Modèle: LogisticRegression (liblinear, class_weight=balanced)\n"
                "- Pipeline: StandardScaler ➜ LogisticRegression\n"
                f"- Seuil de décision: {threshold}"
            )


# ----------------- Main -----------------
def main():
    st.sidebar.title("Navigation")
    page = st.sidebar.radio("Aller à", ["Prediction", "EDA"])

    if page == "Prediction":
        prediction_page()
    elif page == "EDA":
        # try to load CSV
        try:
            df = load_csv("Quality.csv")
        except FileNotFoundError:
            st.error("Fichier Quality.csv introuvable. Place-le dans le même dossier que l'app.")
            return
        eda_page(df)


if __name__ == "__main__":
    main()
