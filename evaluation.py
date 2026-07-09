import torch
from pytorch_metric_learning.utils.accuracy_calculator import AccuracyCalculator


def extraire_connaissances(loader, modele, device):

    modele.eval()
    liste_embeddings = []
    liste_etiquettes = []

    with torch.inference_mode():
        for imgs, etiqs in loader:
            imgs = imgs.to(device)
            signatures = modele(imgs)

            liste_embeddings.append(signatures.cpu())
            liste_etiquettes.append(etiqs)

    tous_les_embeddings = torch.cat(liste_embeddings)
    toutes_les_etiquettes = torch.cat(liste_etiquettes)

    return tous_les_embeddings, toutes_les_etiquettes


def calculer_precision(embeddings_test, etiqs_test, embeddings_train, etiqs_train):
    calculateur = AccuracyCalculator(include=("precision_at_1",), k=1)

    dictionnaire_scores = calculateur.get_accuracy(
        query=embeddings_test,
        reference=embeddings_train,
        query_labels=etiqs_test,
        reference_labels=etiqs_train,
    )

    return dictionnaire_scores["precision_at_1"]
