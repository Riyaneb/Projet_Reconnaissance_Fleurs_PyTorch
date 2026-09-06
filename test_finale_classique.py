import torch
from torch.utils.data import DataLoader
import parametre
from dataset import charger_etiquettes_et_repartition, transf_test
from dataset_classique import DatasetFleursClassClassique
from device import obtenir_materiel
from evaluation_classique import calculer_precision_classique
from modele_classique import ReconnaissanceFleursClassique
from prediction_classique import predire_image_classique, chemin_exemple_classe
from affichage import comparaison


def evaluer_et_predire_classique():
    device = obtenir_materiel()
    etiquette, repartition = charger_etiquettes_et_repartition()

    dataset_test = DatasetFleursClassClassique(repartition["tstid"][0], etiquette['labels'][0], parametre.DOSSIER_DATASET, transformation=transf_test)
    test_loader = DataLoader(dataset_test, batch_size=parametre.TAILLE_BATCH, num_workers=0)

    modele = ReconnaissanceFleursClassique(parametre.NB_CLASSES).to(device)
    modele.load_state_dict(torch.load(parametre.CHEMIN_MODELE_CLASSIQUE, weights_only=True))
    print("Modele classique chargé")

    print("Calcul de la précision sur le test set")
    precision = calculer_precision_classique(test_loader, modele, device)
    print(f"\nScore final classification Cross-Entropy : {precision * 100:.2f} %")

    print("Lancement prédiction : ")
    etiquette_predite, confiance = predire_image_classique(parametre.CHEMIN_IMAGE_TEST, modele, device)
    print(f"Espèce prédite : catégorie n° {etiquette_predite}")
    print(f"Confiance (softmax) : {confiance * 100:.2f} %")

    chemin_exemple = chemin_exemple_classe(dataset_test, etiquette_predite)
    if chemin_exemple is not None:
        comparaison(parametre.CHEMIN_IMAGE_TEST, chemin_exemple, etiquette_predite)
    else:
        print("Aucune image d'exemple trouvée pour cette classe dans le test set")



if __name__ == "__main__":
    evaluer_et_predire_classique()