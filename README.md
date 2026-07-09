# Reconnaissance des espèces de fleurs

Reconnaissance de 102 espèces de fleurs par apprentissage avec tirplet loss avec un ResNet18 pré-entraîné sur le dataset Oxford 102 Flowers.

## Structure du projet


`main.py`           Point d'entrée : `device`, `explorer`, `entrainer`, `evaluer`
`parametre.py`      Paramètres du modèle et du projet  
`device.py`         Détection GPU ou CPU
`dataset.py`        Classe `DatasetFleurs`, chargement des `.mat`, transformations
`modele.py`         Conception du modèle `ReconnaissanceFleurs`
`evaluation.py`     Extraction des embeddings + calcul de la précision
`prediction.py`     Prédiction de la catégorie d'une image de fleur
`train.py`          Boucle d'entraînement avec triplet loss et sauvegarde du meilleur modèle
`test_finale.py`    Charge le meilleur modèle, évalue et fait une predicition sur une image test
 `donnee.py`        Exploration des fichiers `.mat`

## Utilisation

```bash
python main.py device      # vérifie si le GPU est disponible
python main.py explorer    # explore les données matlab
python main.py entrainer   # lance l'entraînement du modèle
python main.py evaluer     # évalue le meilleur modèle et prédit une image
```
