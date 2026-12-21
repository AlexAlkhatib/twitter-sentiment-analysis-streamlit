# ============================================================
# TWITTER SENTIMENT ANALYSIS
# Application Streamlit - Chargement automatique depuis GitHub
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
import io
import nltk
import joblib

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from wordcloud import WordCloud, STOPWORDS

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB

from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Twitter Sentiment Analysis",
    page_icon="🐦",
    layout="wide"
)

DATA_URL = (
    "https://raw.githubusercontent.com/"
    "AlexAlkhatib/sentiment-cleaner-classifier/"
    "main/data/dataset.csv"
)

st.title("🐦 Twitter Sentiment Analysis")

st.write(
    "Analyse les sentiments exprimés dans les tweets "
    "et prédis si un message est positif, neutre ou négatif."
)

st.info(
    "Cette application utilise des modèles de Machine Learning "
    "entraînés sur un dataset de tweets concernant les compagnies aériennes."
)


# ============================================================
# 2. CHARGEMENT AUTOMATIQUE DU DATASET
# ============================================================

@st.cache_data
def load_data(url):
    """Charge et prépare le dataset directement depuis GitHub."""

    df = pd.read_csv(url, low_memory=False)

    required_columns = ["text", "airline_sentiment"]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            "Colonnes absentes du dataset : "
            + ", ".join(missing_columns)
        )

    df = df[["text", "airline_sentiment"]].copy()

    df = df.dropna(
        subset=["text", "airline_sentiment"]
    )

    df["text"] = df["text"].astype(str)

    df["airline_sentiment"] = (
        df["airline_sentiment"]
        .astype(str)
        .str.lower()
        .str.strip()
    )

    valid_sentiments = [
        "negative",
        "neutral",
        "positive"
    ]

    df = df[
        df["airline_sentiment"].isin(valid_sentiments)
    ].copy()

    if df.empty:
        raise ValueError(
            "Aucune ligne valide trouvée dans le dataset."
        )

    sentiment_mapping = {
        "negative": 0,
        "neutral": 1,
        "positive": 2
    }

    df["target"] = df["airline_sentiment"].map(
        sentiment_mapping
    )

    df["length"] = df["text"].str.len()

    return df.reset_index(drop=True)


try:
    with st.spinner("Chargement du dataset depuis GitHub..."):
        dataset = load_data(DATA_URL)

    st.sidebar.success("Dataset chargé automatiquement !")

except Exception as error:
    st.error(
        f"Erreur lors du chargement du dataset : {error}"
    )

    st.info(
        "Vérifie que le dépôt GitHub est public et que le fichier "
        "data/dataset.csv existe bien sur la branche main."
    )

    st.stop()


# ============================================================
# 3. RESSOURCES NLTK
# ============================================================

@st.cache_resource
def load_nltk_resources():
    """Charge les stopwords anglais et le stemmer."""

    try:
        stop_words = set(stopwords.words("english"))

    except LookupError:
        nltk.download(
            "stopwords",
            quiet=True
        )

        stop_words = set(stopwords.words("english"))

    # Conserver la négation
    stop_words.discard("not")

    stemmer = PorterStemmer()

    return stop_words, stemmer


# ============================================================
# 4. NETTOYAGE DES TEXTES
# ============================================================

def clean_text(text, stop_words, stemmer):
    """Nettoie un tweet avant sa transformation numérique."""

    text = str(text)

    # Supprimer les mentions
    text = re.sub(r"@\S+", " ", text)

    # Supprimer les URLs
    text = re.sub(
        r"http\S+|www\S+",
        " ",
        text
    )

    # Garder uniquement les lettres
    text = re.sub(
        r"[^a-zA-Z]",
        " ",
        text
    )

    # Minuscules
    text = text.lower()

    # Tokenisation
    words = text.split()

    # Stopwords et stemming
    words = [
        stemmer.stem(word)
        for word in words
        if word not in stop_words
    ]

    return " ".join(words)


try:
    stop_words, stemmer = load_nltk_resources()

except Exception as error:
    st.error(
        "Impossible de charger les ressources linguistiques : "
        f"{error}"
    )

    st.stop()


with st.spinner("Nettoyage des tweets..."):

    dataset["clean_text"] = dataset["text"].apply(
        lambda text: clean_text(
            text,
            stop_words,
            stemmer
        )
    )

dataset = dataset[
    dataset["clean_text"].str.strip() != ""
].copy()

if dataset.empty:
    st.error("Aucun tweet exploitable après le nettoyage.")
    st.stop()

dataset = dataset.reset_index(drop=True)


# ============================================================
# 5. ENTRAÎNEMENT ET COMPARAISON DES MODÈLES
# ============================================================

@st.cache_resource
def train_models(data):
    """Entraîne et évalue les trois modèles."""

    data = data.copy()

    X_text = data["clean_text"]
    y = data["target"]

    # Vérifier la présence des trois classes
    class_counts = y.value_counts()

    if len(class_counts) != 3:
        raise ValueError(
            "Le dataset doit contenir les trois sentiments : "
            "negative, neutral et positive."
        )

    if class_counts.min() < 2:
        raise ValueError(
            "Chaque sentiment doit contenir au moins deux tweets "
            "pour permettre une séparation stratifiée."
        )

    # Séparation des données avant la vectorisation
    X_train_text, X_test_text, y_train, y_test = train_test_split(
        X_text,
        y,
        test_size=0.20,
        random_state=0,
        stratify=y
    )

    # Vectorisation : apprentissage uniquement sur le train
    vectorizer = CountVectorizer(
        max_features=1500
    )

    X_train = vectorizer.fit_transform(
        X_train_text
    )

    X_test = vectorizer.transform(
        X_test_text
    )

    # GaussianNB nécessite une matrice dense
    X_train_dense = X_train.toarray()
    X_test_dense = X_test.toarray()

    # Définition des modèles
    models = {
        "Random Forest Classifier": RandomForestClassifier(
            random_state=0,
            n_jobs=-1
        ),

        "Gaussian Naive Bayes": GaussianNB(),

        "XGBoost": XGBClassifier(
            random_state=0,
            eval_metric="mlogloss",
            objective="multi:softprob",
            num_class=3,
            n_jobs=-1
        )
    }

    results = []
    trained_models = {}
    predictions = {}

    for name, model in models.items():

        if name == "Gaussian Naive Bayes":
            model.fit(
                X_train_dense,
                y_train
            )

            y_pred = model.predict(
                X_test_dense
            )

        else:
            model.fit(
                X_train,
                y_train
            )

            y_pred = model.predict(
                X_test
            )

        trained_models[name] = model
        predictions[name] = y_pred

        results.append({
            "Model": name,

            "Accuracy": accuracy_score(
                y_test,
                y_pred
            ),

            "Precision": precision_score(
                y_test,
                y_pred,
                average="weighted",
                zero_division=0
            ),

            "Recall": recall_score(
                y_test,
                y_pred,
                average="weighted",
                zero_division=0
            ),

            "F1 Score": f1_score(
                y_test,
                y_pred,
                average="weighted",
                zero_division=0
            )
        })

    results_df = pd.DataFrame(results)

    # Sélection du meilleur modèle
    best_model_name = results_df.loc[
        results_df["F1 Score"].idxmax(),
        "Model"
    ]

    best_model = trained_models[best_model_name]

    best_predictions = predictions[best_model_name]

    # Matrice de confusion
    cm = confusion_matrix(
        y_test,
        best_predictions,
        labels=[0, 1, 2]
    )

    # Rapport de classification
    report = classification_report(
        y_test,
        best_predictions,
        labels=[0, 1, 2],
        target_names=[
            "Negative",
            "Neutral",
            "Positive"
        ],
        output_dict=True,
        zero_division=0
    )

    return (
        results_df,
        vectorizer,
        trained_models,
        best_model,
        best_model_name,
        y_test,
        best_predictions,
        cm,
        report
    )


# ============================================================
# 6. LANCEMENT DE L'ENTRAÎNEMENT
# ============================================================

with st.spinner(
    "Entraînement des modèles en cours... "
    "Cela peut prendre quelques minutes."
):

    try:
        (
            results,
            vectorizer,
            trained_models,
            best_model,
            best_model_name,
            y_test,
            best_predictions,
            cm,
            report
        ) = train_models(dataset)

    except Exception as error:
        st.error(
            f"Erreur pendant l'entraînement : {error}"
        )

        st.stop()


st.success("Entraînement terminé !")

st.sidebar.success(
    f"Meilleur modèle : {best_model_name}"
)


# ============================================================
# 7. TABLEAU DE BORD
# ============================================================

st.header("📊 Tableau de bord")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Nombre de tweets",
    f"{len(dataset):,}"
)

col2.metric(
    "Tweets négatifs",
    f"{(dataset['airline_sentiment'] == 'negative').sum():,}"
)

col3.metric(
    "Tweets neutres",
    f"{(dataset['airline_sentiment'] == 'neutral').sum():,}"
)

col4.metric(
    "Tweets positifs",
    f"{(dataset['airline_sentiment'] == 'positive').sum():,}"
)

st.write("### Aperçu du dataset")

st.dataframe(
    dataset[
        [
            "text",
            "airline_sentiment",
            "length"
        ]
    ].head(10),
    use_container_width=True
)

st.write("### Statistiques descriptives")

st.dataframe(
    dataset[["length"]].describe().T,
    use_container_width=True
)


# ============================================================
# 8. ONGLETS
# ============================================================

tab1, tab2, tab3, tab4 = st.tabs([
    "🔎 Exploration",
    "📈 Visualisations",
    "🤖 Performance des modèles",
    "🐦 Analyse d'un tweet"
])


# ============================================================
# ONGLET 1 : EXPLORATION
# ============================================================

with tab1:

    st.subheader("Exploration des tweets")

    col1, col2 = st.columns(2)

    with col1:

        st.write("**Dimensions du dataset**")

        st.write(
            f"Nombre de lignes : {dataset.shape[0]}"
        )

        st.write(
            f"Nombre de colonnes : {dataset.shape[1]}"
        )

    with col2:

        st.write("**Valeurs manquantes**")

        missing = dataset.isnull().sum()

        st.dataframe(
            missing.rename("Valeurs manquantes"),
            use_container_width=True
        )

    st.write("### Répartition des sentiments")

    sentiment_counts = dataset[
        "airline_sentiment"
    ].value_counts()

    st.bar_chart(sentiment_counts)

    selected_sentiment = st.selectbox(
        "Filtrer les tweets par sentiment",
        [
            "Tous",
            "negative",
            "neutral",
            "positive"
        ]
    )

    if selected_sentiment == "Tous":

        filtered_data = dataset

    else:

        filtered_data = dataset[
            dataset["airline_sentiment"] == selected_sentiment
        ]

    st.dataframe(
        filtered_data[
            [
                "text",
                "airline_sentiment",
                "length"
            ]
        ].head(100),
        use_container_width=True
    )


# ============================================================
# ONGLET 2 : VISUALISATIONS
# ============================================================

with tab2:

    st.subheader("Analyse graphique des tweets")

    # Répartition des sentiments
    st.write("### Répartition des sentiments")

    fig, ax = plt.subplots(figsize=(8, 4))

    sns.countplot(
        data=dataset,
        x="airline_sentiment",
        order=[
            "negative",
            "neutral",
            "positive"
        ],
        ax=ax
    )

    ax.set_xlabel("Sentiment")
    ax.set_ylabel("Nombre de tweets")

    st.pyplot(fig)
    plt.close(fig)

    # Distribution de la longueur
    st.write("### Distribution de la longueur des tweets")

    fig, ax = plt.subplots(figsize=(8, 4))

    sns.histplot(
        data=dataset,
        x="length",
        bins=40,
        kde=True,
        ax=ax
    )

    ax.set_xlabel("Longueur du tweet")
    ax.set_ylabel("Nombre de tweets")

    st.pyplot(fig)
    plt.close(fig)

    # Longueur moyenne
    st.write("### Longueur moyenne par sentiment")

    average_length = dataset.groupby(
        "airline_sentiment"
    )["length"].mean()

    st.bar_chart(average_length)

    # Word Cloud
    st.write("### ☁️ Word Cloud")

    sentiment_for_cloud = st.selectbox(
        "Choisir le sentiment pour le nuage de mots",
        [
            "Tous",
            "negative",
            "neutral",
            "positive"
        ]
    )

    if sentiment_for_cloud == "Tous":

        cloud_text = " ".join(
            dataset["clean_text"].astype(str)
        )

    else:

        cloud_text = " ".join(
            dataset.loc[
                dataset["airline_sentiment"] == sentiment_for_cloud,
                "clean_text"
            ].astype(str)
        )

    if cloud_text.strip():

        wordcloud = WordCloud(
            width=900,
            height=450,
            background_color="black",
            stopwords=set(STOPWORDS),
            min_font_size=10
        ).generate(cloud_text)

        fig, ax = plt.subplots(figsize=(10, 5))

        ax.imshow(
            wordcloud,
            interpolation="bilinear"
        )

        ax.axis("off")

        st.pyplot(fig)
        plt.close(fig)

    else:

        st.warning(
            "Aucun texte disponible pour ce nuage de mots."
        )


# ============================================================
# ONGLET 3 : PERFORMANCE DES MODÈLES
# ============================================================

with tab3:

    st.subheader("Comparaison des modèles")

    st.dataframe(
        results.style.format({
            "Accuracy": "{:.3f}",
            "Precision": "{:.3f}",
            "Recall": "{:.3f}",
            "F1 Score": "{:.3f}"
        }),
        use_container_width=True
    )

    st.success(
        f"Meilleur modèle selon le F1 Score : {best_model_name}"
    )

    # Comparaison graphique
    st.write("### Comparaison des scores")

    st.bar_chart(
        results.set_index("Model")[
            [
                "Accuracy",
                "Precision",
                "Recall",
                "F1 Score"
            ]
        ]
    )

    # Matrice de confusion
    st.write("### Matrice de confusion")

    fig, ax = plt.subplots(figsize=(7, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=[
            "Negative",
            "Neutral",
            "Positive"
        ],
        yticklabels=[
            "Negative",
            "Neutral",
            "Positive"
        ],
        ax=ax
    )

    ax.set_xlabel("Sentiment prédit")
    ax.set_ylabel("Sentiment réel")

    st.pyplot(fig)
    plt.close(fig)

    # Rapport de classification
    st.write("### Rapport de classification")

    report_df = pd.DataFrame(report).T

    st.dataframe(
        report_df.round(3),
        use_container_width=True
    )

    # Télécharger les résultats
    csv_results = results.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="📥 Télécharger les résultats CSV",
        data=csv_results,
        file_name="twitter_sentiment_results.csv",
        mime="text/csv"
    )


# ============================================================
# ONGLET 4 : ANALYSE D'UN NOUVEAU TWEET
# ============================================================

with tab4:

    st.subheader("🐦 Prédire le sentiment d'un tweet")

    st.write(
        "Saisis un tweet en anglais pour déterminer "
        "s'il exprime un sentiment positif, neutre ou négatif."
    )

    new_tweet = st.text_area(
        "Écris ton tweet ici :",
        placeholder="I love this flight so much!",
        height=120
    )

    if st.button(
        "Analyser le tweet",
        use_container_width=True
    ):

        if not new_tweet.strip():

            st.warning("Veuillez saisir un tweet.")

        else:

            # Nettoyage
            cleaned_tweet = clean_text(
                new_tweet,
                stop_words,
                stemmer
            )

            if not cleaned_tweet.strip():

                st.warning(
                    "Le tweet ne contient pas suffisamment "
                    "de texte exploitable."
                )

            else:

                # Vectorisation
                new_tweet_vector = vectorizer.transform(
                    [cleaned_tweet]
                )

                # GaussianNB attend une matrice dense
                if best_model_name == "Gaussian Naive Bayes":

                    new_tweet_vector = (
                        new_tweet_vector.toarray()
                    )

                # Prédiction
                prediction = best_model.predict(
                    new_tweet_vector
                )[0]

                sentiment_labels = {
                    0: "Négatif",
                    1: "Neutre",
                    2: "Positif"
                }

                sentiment_emojis = {
                    0: "😠",
                    1: "😐",
                    2: "😊"
                }

                predicted_sentiment = sentiment_labels[
                    int(prediction)
                ]

                emoji = sentiment_emojis[
                    int(prediction)
                ]

                st.write("### Résultat de l'analyse")

                st.success(
                    f"{emoji} Sentiment détecté : "
                    f"**{predicted_sentiment}**"
                )

                st.write("**Tweet original :**")

                st.info(new_tweet)

                st.write("**Tweet après nettoyage :**")

                st.code(cleaned_tweet)

                st.caption(
                    f"Prédiction réalisée avec : {best_model_name}"
                )


# ============================================================
# 9. TÉLÉCHARGEMENT DU MODÈLE
# ============================================================

st.sidebar.markdown("---")

st.sidebar.header("📥 Télécharger le modèle")

# Sauvegarder le vectorizer et le modèle ensemble
model_package = {
    "vectorizer": vectorizer,
    "model": best_model,
    "model_name": best_model_name,
    "sentiment_mapping": {
        "negative": 0,
        "neutral": 1,
        "positive": 2
    },
    "cleaning_description": (
        "Remove mentions and URLs, lowercase, "
        "remove non-letters, English stopwords "
        "except not, Porter stemming."
    )
}

model_buffer = io.BytesIO()

joblib.dump(
    model_package,
    model_buffer
)

model_buffer.seek(0)

st.sidebar.download_button(
    label="Télécharger le modèle entraîné",
    data=model_buffer.getvalue(),
    file_name="twitter_sentiment_model.pkl",
    mime="application/octet-stream"
)

st.sidebar.markdown("---")

st.sidebar.caption(
    "🐦 Twitter Sentiment Analysis"
)