import matplotlib.pyplot as plt
from PIL import Image

def comparaison(chemin_image_test,chemin_image_predite, etiquette):
    image_test = Image.open(chemin_image_test).convert("RGB")
    image_predite = Image.open(chemin_image_predite).convert("RGB")

    plt.figure(figsize=(14, 7))
    plt.subplot(1,2,1)
    plt.imshow(image_test)
    plt.title("Image testée")
    plt.axis("off")

    plt.subplot(1,2,2)
    plt.imshow(image_predite)
    plt.title(f"Espèce prédite : {etiquette}")
    plt.axis("off")

    plt.tight_layout()
    plt.show()