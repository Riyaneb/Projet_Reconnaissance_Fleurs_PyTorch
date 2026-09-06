import argparse
from device import obtenir_materiel


def main():
    parser = argparse.ArgumentParser(description="Reconnaissance de plantes par apprentissage")
    parser.add_argument(
        "action",
        choices=["device", "explorer", "entrainer", "evaluer", "entrainer_classique", "evaluer_classique"],
        help="Action à exécuter"
    )
    args = parser.parse_args()

    if args.action == "device":
        print(f"Torch utilisera : {obtenir_materiel()}")

    elif args.action == "explorer":
        from donnee import explorer
        explorer()

    elif args.action == "entrainer":
        from train import entrainer
        entrainer()

    elif args.action == "entrainer_classique":
        from train_classique import entrainer_classique
        entrainer_classique()

    elif args.action == "evaluer":
        from test_finale import evaluer_et_predire
        evaluer_et_predire()

    elif args.action == "evaluer_classique":
        from test_finale_classique import evaluer_et_predire_classique
        evaluer_et_predire_classique()


if __name__ == "__main__":
    main()
