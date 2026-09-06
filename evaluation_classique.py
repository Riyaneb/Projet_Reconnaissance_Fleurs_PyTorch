import torch
 
 
def calculer_precision_classique(loader, modele, device):
    modele.eval()
    correct, total_images = 0, 0
 
    with torch.inference_mode():
        for images, etiquettes in loader:
            images, etiquettes = images.to(device), etiquettes.to(device)
            sorties = modele(images)
            predictions = sorties.argmax(dim=1)
            correct += (predictions == etiquettes).sum().item()
            total_images += etiquettes.size(0)
 
    return correct / total_images
 
