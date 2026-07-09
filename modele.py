import torch.nn as nn
from torchvision import models
import parametre


class ReconnaissanceFleurs(nn.Module):
    def __init__(self):
        super().__init__()
        modele_base = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        self.caracteristiques = nn.Sequential(*list(modele_base.children())[:-1])
        self.couche_final = nn.Linear(modele_base.fc.in_features, parametre.TAILLE_EMBEDDING)

    def forward(self, X):
        X = self.caracteristiques(X)
        X = X.view(X.size(0), -1)
        X = self.couche_final(X)
        X = nn.functional.normalize(X, p=2, dim=1)
        return X
