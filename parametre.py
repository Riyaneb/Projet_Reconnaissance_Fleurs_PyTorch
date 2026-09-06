import os

DOSSIER_RACINE = os.path.dirname(os.path.abspath(__file__))
DOSSIER_DATASET = os.path.join(DOSSIER_RACINE, "102flowers", "jpg")
CHEMIN_LABELS = os.path.join(DOSSIER_RACINE, "imagelabels.mat")
CHEMIN_SETID = os.path.join(DOSSIER_RACINE, "setid.mat")
CHEMIN_MODELE = os.path.join(DOSSIER_RACINE, "meilleur_modele_fleurs.pth")
CHEMIN_IMAGE_TEST = os.path.join(DOSSIER_RACINE, "marguerite_image_test.jpg")
CHEMIN_MODELE_CLASSIQUE = os.path.join(DOSSIER_RACINE, "meilleur_modele_classique_fleurs.pth")
NB_CLASSES = 102

TAILLE_IMAGE = (224, 224)
TAILLE_BATCH = 32
NB_IMAGES_PAR_CLASSE = 4       
TAUX_APPRENTISSAGE = 0.0001
NB_EPOCHS = 20
NB_EPOCHS_CLASSIQUE = 20
MARGE_TRIPLET = 0.3
TAILLE_EMBEDDING = 128


MOYENNE = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
