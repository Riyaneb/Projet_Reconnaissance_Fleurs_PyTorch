import torch
from torch.utils.data import DataLoader
import parametre
from dataset import DatasetFleurs, charger_etiquettes_et_repartition, transf_test
from device import obtenir_materiel
from evaluation import extraire_connaissances, calculer_precision
from modele import ReconnaissanceFleurs
from prediction import predire_image, chemin_image
from affichage import comparaison


def evaluer_et_predire():
    device = obtenir_materiel()
    etiquette, repartition = charger_etiquettes_et_repartition()

    dataset_train = DatasetFleurs(repartition["trnid"][0], etiquette['labels'][0], parametre.DOSSIER_DATASET, transformation=transf_test)
    train_loader = DataLoader(dataset_train, batch_size=parametre.TAILLE_BATCH, num_workers=0)

    dataset_test = DatasetFleurs(repartition["tstid"][0], etiquette['labels'][0], parametre.DOSSIER_DATASET, transformation=transf_test)
    test_loader = DataLoader(dataset_test, batch_size=parametre.TAILLE_BATCH, num_workers=0)

    modele = ReconnaissanceFleurs().to(device)
    modele.load_state_dict(torch.load(parametre.CHEMIN_MODELE, weights_only=True))
    print("Modele chargé")

    print("Création de la base de données de référence.")
    embeddings_train, etiqs_train = extraire_connaissances(train_loader, modele, device)

    print("Extraction des signatures des images test")
    embeddings_test, etiqs_test = extraire_connaissances(test_loader, modele, device)

    print("Comparaison des distances et calcul du score final")
    score_final = calculer_precision(embeddings_test, etiqs_test, embeddings_train, etiqs_train)

    print(f"\nScore final : {score_final * 100:.2f} %")

    print("Lancement prédiciton : ")
    etiquette_predite, distance_minimale, indice_voisin_proche = predire_image(parametre.CHEMIN_IMAGE_TEST, modele, embeddings_train, etiqs_train, device)
    print("Prediciton terminée")
    print(f"L'image la plus ressemblante dans la base de données appartient à la catégorie n° {etiquette_predite}")
    print(f"Distance mathématique avec cette plante : {distance_minimale:.4f}")

    chemin_image_predite = chemin_image(dataset_train, indice_voisin_proche)
    comparaison(parametre.CHEMIN_IMAGE_TEST, chemin_image_predite, etiquette_predite)

if __name__ == "__main__":
    evaluer_et_predire()
