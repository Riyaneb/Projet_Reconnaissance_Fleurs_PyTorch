import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import parametre
from dataset import charger_etiquettes_et_repartition, transf_train, transf_test, transf_val
from dataset_classique import DatasetFleursClassClassique
from modele_classique import ReconnaissanceFleursClassique
from device import obtenir_materiel
from evaluation_classique import calculer_precision_classique

def construire_loaders(etiquette, repartition):
    dataset_train = DatasetFleursClassClassique(repartition["trnid"][0], etiquette['labels'][0], parametre.DOSSIER_DATASET, transformation=transf_train)

    train_loader = DataLoader(dataset_train, batch_size=parametre.TAILLE_BATCH, shuffle=True, num_workers=0, pin_memory=True)

    dataset_test = DatasetFleursClassClassique(repartition["tstid"][0], etiquette['labels'][0], parametre.DOSSIER_DATASET, transformation=transf_test)
    test_loader = DataLoader(dataset_test, batch_size=parametre.TAILLE_BATCH, num_workers=0)

    dataset_validation = DatasetFleursClassClassique(repartition["valid"][0], etiquette['labels'][0], parametre.DOSSIER_DATASET, transformation=transf_val)
    validation_loader = DataLoader(dataset_validation, batch_size=parametre.TAILLE_BATCH, num_workers=0)

    return train_loader, test_loader, validation_loader



def entrainer_classique():
    device = obtenir_materiel()
    etiquette, repartition = charger_etiquettes_et_repartition()
    train_loader, test_loader, validation_loader = construire_loaders(etiquette, repartition)
    print(f"Nombre d'images (train) : {len(train_loader.dataset)}")

    modele = ReconnaissanceFleursClassique(nb_fleurs=parametre.NB_CLASSES).to(device)
    fn_perte = nn.CrossEntropyLoss()
    optimizer = optim.Adam(modele.parameters(),lr=parametre.TAUX_APPRENTISSAGE)

    meilleure_perte_valid = float('inf')

    for e in range(parametre.NB_EPOCHS_CLASSIQUE):
        total = 0
        modele.train()
        for images, etiquettes in tqdm(train_loader, desc=f"Entraînement Époque {e}"):
            images, etiquettes = images.to(device), etiquettes.to(device)
            optimizer.zero_grad()
            sorties = modele(images)
            perte = fn_perte(sorties, etiquettes)
            perte.backward()
            optimizer.step()
            total += perte.item()
        modele.eval()
        total_val = 0
        with torch.inference_mode():
            for images_val, etiquettes_val in validation_loader:
                images_val, etiquettes_val = images_val.to(device), etiquettes_val.to(device)
                sorties_val = modele(images_val)
                perte_val = fn_perte(sorties_val, etiquettes_val)
                total_val += perte_val.item()
        perte_moyen_train = total / len(train_loader)
        perte_moyen_valid = total_val / len(validation_loader)
        print(f"Époque {e} : Perte moyenne train = {perte_moyen_train:.4f}, Perte moyenne validation = {perte_moyen_valid:.4f}")

        if perte_moyen_valid < meilleure_perte_valid:
            meilleure_perte_valid = perte_moyen_valid
            torch.save(modele.state_dict(), parametre.CHEMIN_MODELE_CLASSIQUE)
            print(f"Meilleur modèle sauvegardé")

    precision  = calculer_precision_classique(test_loader, modele,device)
    print(f"Époque {e} : Précision sur le test = {precision * 100:.2f} %")

if __name__ == "__main__":
    entrainer_classique()

