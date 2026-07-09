import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from pytorch_metric_learning import samplers, miners, losses
from tqdm import tqdm
import parametre
from dataset import DatasetFleurs, charger_etiquettes_et_repartition, transf_train, transf_test, transf_val
from device import obtenir_materiel
from evaluation import extraire_connaissances, calculer_precision
from modele import ReconnaissanceFleurs


def construire_loaders(etiquette, repartition):
    dataset_train = DatasetFleurs(repartition["trnid"][0], etiquette['labels'][0], parametre.DOSSIER_DATASET, transformation=transf_train)

    liste_train_etiquettes = []
    for i in repartition['trnid'][0]:
        liste_train_etiquettes.append(etiquette['labels'][0][i - 1])

    samples_train = samplers.MPerClassSampler(labels=liste_train_etiquettes,m=parametre.NB_IMAGES_PAR_CLASSE,batch_size=parametre.TAILLE_BATCH,length_before_new_iter=len(dataset_train))
    train_loader = DataLoader(dataset_train, batch_size=parametre.TAILLE_BATCH, sampler=samples_train, num_workers=0, pin_memory=True)

    dataset_test = DatasetFleurs(repartition["tstid"][0], etiquette['labels'][0], parametre.DOSSIER_DATASET, transformation=transf_test)
    test_loader = DataLoader(dataset_test, batch_size=parametre.TAILLE_BATCH, num_workers=0)

    dataset_validation = DatasetFleurs(repartition["valid"][0], etiquette['labels'][0], parametre.DOSSIER_DATASET, transformation=transf_val)
    validation_loader = DataLoader(dataset_validation, batch_size=parametre.TAILLE_BATCH, num_workers=0)

    return train_loader, test_loader, validation_loader


def entrainer():
    device = obtenir_materiel()
    etiquette, repartition = charger_etiquettes_et_repartition()
    train_loader, test_loader, validation_loader = construire_loaders(etiquette, repartition)

    print(f"Nombre d'image : {len(train_loader.dataset)}")

    modele = ReconnaissanceFleurs().to(device)
    miner = miners.MultiSimilarityMiner()
    fn_perte = losses.TripletMarginLoss(margin=parametre.MARGE_TRIPLET)
    optimizer = optim.Adam(modele.parameters(), lr=parametre.TAUX_APPRENTISSAGE)

    meilleure_perte_valid = float('inf')

    for e in range(parametre.NB_EPOCHS):
        total = 0
        modele.train()
        for images, etiquettes in tqdm(train_loader, desc=f"Entraînement Époque {e}"):
            images, etiquettes = images.to(device), etiquettes.to(device)
            optimizer.zero_grad()
            embeddings = modele(images)
            pairs_difficile = miner(embeddings, etiquettes)
            perte = fn_perte(embeddings, etiquettes, pairs_difficile)
            perte.backward()
            optimizer.step()
            total += perte.item()

        modele.eval()
        total_val = 0
        with torch.inference_mode():
            for images_val, etiquettes_val in validation_loader:
                images_val, etiquettes_val = images_val.to(device), etiquettes_val.to(device)
                embeddings_val = modele(images_val)
                pairs_diff_val = miner(embeddings_val, etiquettes_val)
                perte_val = fn_perte(embeddings_val, etiquettes_val, pairs_diff_val)
                total_val += perte_val.item()

        perte_moyen_train = total / len(train_loader)
        perte_moyen_val = total_val / len(validation_loader)
        print(f"Époque {e} -> Perte Train : {perte_moyen_train:.4f} | Perte Valid : {perte_moyen_val:.4f}")

        if perte_moyen_val < meilleure_perte_valid:
            meilleure_perte_valid = perte_moyen_val
            torch.save(modele.state_dict(), parametre.CHEMIN_MODELE)
            print("Nouveau meilleur modèle sauvegardé")

    print("Création de la base de données de référence")
    embeddings_train, etiqs_train = extraire_connaissances(train_loader, modele, device)

    print("Extraction des signatures des images test")
    embeddings_test, etiqs_test = extraire_connaissances(test_loader, modele, device)

    print("Comparaison des distances et calcul du score final")
    score_final = calculer_precision(embeddings_test, etiqs_test, embeddings_train, etiqs_train)

    print("\n")
    print(f"Score final : {score_final * 100:.2f} %")


if __name__ == "__main__":
    entrainer()
