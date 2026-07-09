import os
from PIL import Image
from scipy.io import loadmat
from torch.utils.data import Dataset
from torchvision import transforms
import parametre

class DatasetFleurs(Dataset):
    def __init__(self, liste_id, liste_etiquettes, dossier, transformation=None):
        self.liste_id = liste_id
        self.liste_etiquettes = liste_etiquettes
        self.dossier = dossier
        self.transformation = transformation

    def __len__(self):
        return len(self.liste_id)

    def __getitem__(self, indice):
        numero = self.liste_id[indice]
        nom_image = f'image_{numero:05d}.jpg'
        chemin = os.path.join(self.dossier, nom_image)
        image = Image.open(chemin).convert("RGB")

        if self.transformation is not None:
            image = self.transformation(image)

        etiquette = self.liste_etiquettes[numero - 1]
        return image, etiquette


def charger_etiquettes_et_repartition():
    etiquette = loadmat(parametre.CHEMIN_LABELS)
    repartition = loadmat(parametre.CHEMIN_SETID)
    return etiquette, repartition


transf_train = transforms.Compose([
    transforms.Resize(parametre.TAILLE_IMAGE),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=parametre.MOYENNE, std=parametre.STD)
])


transf_test = transforms.Compose([
    transforms.Resize(parametre.TAILLE_IMAGE),
    transforms.ToTensor(),
    transforms.Normalize(mean=parametre.MOYENNE, std=parametre.STD)
])

transf_val = transf_test
