from flask import Flask, render_template, request
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

app = Flask(__name__)

# Charger les fichiers CSV
try:
    agriculteurs = pd.read_csv('agriculteurs.csv')
    produits = pd.read_csv('produits.csv')
except FileNotFoundError as e:
    print(f"Erreur : Fichier CSV introuvable. Assure-toi que 'agriculteurs.csv' et 'produits.csv' sont dans le répertoire courant.")
    print(f"Détails de l'erreur : {e}")
    exit(1)

# Encoder les colonnes catégoriques
label_encoders = {}
for col in ['Région', 'Type_Sol', 'Culture_Principale', 'Adaptation']:
    if col in agriculteurs.columns or col in produits.columns:
        label_encoders[col] = LabelEncoder().fit(
            pd.concat([
                agriculteurs[col] if col in agriculteurs else pd.Series(),
                produits[col] if col in produits else pd.Series()
            ], ignore_index=True)
        )
    else:
        print(f"Attention : La colonne '{col}' n'existe pas dans les données.")
# Préparer les données
def preprocess_data(data, label_encoders, columns):
    result = data.copy()
    for col in columns:
        if col in label_encoders and col in result:
            result[col] = label_encoders[col].transform(result[col])
    return result

agriculteurs_encoded = preprocess_data(agriculteurs.copy(), label_encoders, ['Région', 'Type_Sol', 'Culture_Principale'])
produits_encoded = preprocess_data(produits.copy(), label_encoders, ['Région', 'Adaptation'])

# Normaliser les caractéristiques numériques
numeric_features = ['Surface_Hectares', 'Rendement_Tonnes_Par_Ha', 'Âge_Exploitant', 'Distance_Marché_Km']
scaler = MinMaxScaler()
if all(feature in agriculteurs.columns for feature in numeric_features):
    agriculteurs_encoded[numeric_features] = scaler.fit_transform(agriculteurs_encoded[numeric_features])

# Fonction pour trouver des agriculteurs similaires
def trouver_agriculteurs_similaires(region, type_sol, culture_principale, surface, rendement, age, distance_marche, n=5):
    # Création d'un vecteur utilisateur avec les entrées
    user_data = pd.DataFrame({
        'Région': [label_encoders['Région'].transform([region])[0]],
        'Type_Sol': [label_encoders['Type_Sol'].transform([type_sol])[0]],
        'Culture_Principale': [label_encoders['Culture_Principale'].transform([culture_principale])[0]],
        'Surface_Hectares': [surface],
        'Rendement_Tonnes_Par_Ha': [rendement],
        'Âge_Exploitant': [age],
        'Distance_Marché_Km': [distance_marche]
    })
    
    # Normaliser les caractéristiques numériques du nouvel utilisateur
    if all(feature in user_data.columns for feature in numeric_features):
        user_data[numeric_features] = scaler.transform(user_data[numeric_features])
    
    # Sélectionner les mêmes colonnes de l'ensemble d'agriculteurs encodés
    agriculteurs_features = agriculteurs_encoded[['Région', 'Type_Sol', 'Culture_Principale', 'Surface_Hectares', 
                                              'Rendement_Tonnes_Par_Ha', 'Âge_Exploitant', 'Distance_Marché_Km']]
    
    # Calculer la similarité entre l'utilisateur et tous les agriculteurs
    similarities = cosine_similarity(user_data, agriculteurs_features)
    
    # Obtenir les indices des agriculteurs les plus similaires
    similar_indices = np.argsort(similarities[0])[::-1][:n]
    
    return similar_indices, similarities[0][similar_indices]

# Fonction de recommandation hybride
def recommander_produit_hybride(region, type_sol, culture_principale, probleme, surface, rendement, age, distance_marche):
    # Trouver des agriculteurs similaires
    similar_indices, similarity_scores = trouver_agriculteurs_similaires(region, type_sol, culture_principale, 
                                                                        surface, rendement, age, distance_marche)
    
    # Obtenir les problèmes des agriculteurs similaires
    problemes_similaires = agriculteurs.iloc[similar_indices]['Problème'].tolist()
    
    # Trouver les produits correspondant aux agriculteurs similaires
    recommendations_collab = []
    
    for i, idx in enumerate(similar_indices):
        agri = agriculteurs.iloc[idx]
        recs = produits[produits['Région'] == agri['Région']].to_dict(orient='records')
        
        for rec in recs:
            rec['score'] = similarity_scores[i]
            rec['agriculteur_similaire'] = f"Agriculteur #{agri['Agriculteur_ID']} ({agri['Région']})"
            rec['probleme_similaire'] = agri['Problème']
            recommendations_collab.append(rec)
    
    # Trier par score
    recommendations_collab = sorted(recommendations_collab, key=lambda x: x['score'], reverse=True)
    
    # Éliminer les doublons basés sur le nom du produit
    unique_recs = {}
    for rec in recommendations_collab:
        if rec['Nom_Produit'] not in unique_recs:
            unique_recs[rec['Nom_Produit']] = rec
    
    # Prendre les 5 meilleures recommandations uniques
    top_recommendations = list(unique_recs.values())[:5]
    
    return top_recommendations

# Route pour la page d'accueil
@app.route('/')
def home():
    regions = agriculteurs['Région'].unique().tolist()
    types_sol = agriculteurs['Type_Sol'].unique().tolist()
    cultures = agriculteurs['Culture_Principale'].unique().tolist()
    problemes = agriculteurs['Problème'].unique().tolist()
    
    return render_template('index.html', regions=regions, types_sol=types_sol, 
                           cultures=cultures, problemes=problemes)

# Route pour les recommandations
@app.route('/recommender', methods=['POST'])
def recommender():
    region = request.form['region']
    type_sol = request.form['type_sol']
    culture_principale = request.form['culture_principale']
    probleme = request.form['probleme']
    
    # Valeurs par défaut pour les champs numériques
    try:
        surface = float(request.form.get('surface', 5.0))
        rendement = float(request.form.get('rendement', 1.0))
        age = float(request.form.get('age', 40))
        distance_marche = float(request.form.get('distance_marche', 15))
    except ValueError:
        surface = 5.0
        rendement = 1.0
        age = 40
        distance_marche = 15
    
    # Récupérer les recommandations hybrides
    recommendations = recommander_produit_hybride(region, type_sol, culture_principale, probleme, 
                                               surface, rendement, age, distance_marche)
    
    # Trouver des agriculteurs similaires pour affichage
    similar_indices, _ = trouver_agriculteurs_similaires(region, type_sol, culture_principale, 
                                                       surface, rendement, age, distance_marche, n=3)
    similar_farmers = agriculteurs.iloc[similar_indices].to_dict(orient='records')
    
    return render_template('recommender.html', recommendations=recommendations, 
                           similar_farmers=similar_farmers,
                           user_info={
                               'region': region,
                               'type_sol': type_sol,
                               'culture_principale': culture_principale,
                               'probleme': probleme,
                               'surface': surface,
                               'rendement': rendement,
                               'age': age,
                               'distance_marche': distance_marche
                           })

if __name__ == "__main__":
    app.run(debug=True)