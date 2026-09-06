import os
import torch
from PIL import Image
from dataset import transf_test
 
 
def predire_image_classique(chemin_image, modele, device):
    image = Image.open(chemin_image).convert('RGB')
    image_transf = transf_test(image).unsqueeze(0).to(device)
 
    modele.eval()
    with torch.inference_mode():
        logits = modele(image_transf).cpu()
        probabilites = torch.softmax(logits, dim=1)
 
    confiance, indice_predit = torch.max(probabilites, dim=1)
    etiquette_predite = indice_predit.item() + 1
 
    return etiquette_predite, confiance.item()
 
def chemin_exemple_classe(dataset, etiquette_cible):
    for i in dataset.liste_id:
        etiquette = dataset.liste_etiquettes[i - 1]
        if etiquette == etiquette_cible:
            nom_image = f'image_{i:05d}.jpg'
            return os.path.join(dataset.dossier, nom_image)
    return None
 
