# 🐦 Twitter Sentiment Analysis

Application Streamlit qui analyse les sentiments de tweets de compagnies aériennes (négatif, neutre, positif) et prédit le sentiment d'un nouveau tweet.

## Dépendances

Voir `requirements.txt` : streamlit, pandas, numpy, matplotlib, seaborn, scipy, nltk, wordcloud, joblib, scikit-learn, xgboost.

## Lancer l'application

```
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Application en ligne : https://twitter-sentiment-analysis-stream-app.streamlit.app

## Déploiement (Streamlit Community Cloud)

1. Colle le contenu de `streamlit_app.py` dans le fichier `streamlit_app.py` du dépôt GitHub.
2. Colle le contenu de `requirements.txt` dans le fichier `requirements.txt` du dépôt GitHub.
3. Le fichier `data/dataset.csv` doit rester présent sur la branche `main` du dépôt `sentiment-cleaner-classifier`.
