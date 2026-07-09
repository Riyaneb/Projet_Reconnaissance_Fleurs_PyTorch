import torch
from PIL import Image
from dataset import transf_test


def predire_image(chemin_image, modele, embeddings_train, etiqs_train, device):
    image = Image.open(chemin_image).convert('RGB')
    image_transf = transf_test(image).unsqueeze(0).to(device)

    modele.eval()
    with torch.inference_mode():
        signature_image = modele(image_transf).cpu()

    distance = torch.cdist(signature_image, embeddings_train)
    distance_minimale, indice_voisin_proche = torch.min(distance, dim=1)

    etiquette_predite = etiqs_train[indice_voisin_proche].item()

    return etiquette_predite, distance_minimale.item()
