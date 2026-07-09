import argparse
from device import obtenir_materiel


def main():
    parser = argparse.ArgumentParser(description="Reconnaissance de plantes par apprentissage")
    parser.add_argument(
        "action",
        choices=["device", "explorer", "entrainer", "evaluer"],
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

    elif args.action == "evaluer":
        from test_finale import evaluer_et_predire
        evaluer_et_predire()


if __name__ == "__main__":
    main()
