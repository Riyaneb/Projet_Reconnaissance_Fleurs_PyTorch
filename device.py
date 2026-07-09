import torch


def obtenir_materiel():
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


if __name__ == "__main__":
    materiel = obtenir_materiel()
    print(f"Torch utilisera : {materiel}")
