from dataset import DatasetFleurs

#On reprend le dataset de fleurs mais on modifie les étiquettes pour qu'elles soient comprises entre 0 et 99 au lieu de 1 et 100.
class DatasetFleursClassClassique(DatasetFleurs):

    def __getitem__(self, indice):
        image, etiquette = super().__getitem__(indice)
        return image, etiquette - 1
