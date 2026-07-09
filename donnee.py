import numpy as np
from dataset import charger_etiquettes_et_repartition

def explorer():
    etiquette, repartition = charger_etiquettes_et_repartition()

    print("Liste des clés de imagelabels.mat : \n")
    print(etiquette.keys())

    print("Forme de imagelabels.mat : \n")
    print(etiquette['labels'].shape)

    print("Liste des etiquettes de imagelabels.mat\n")
    print(etiquette['labels'][0])

    print("Liste des clés de setid.mat : ")
    print(repartition.keys())

    print("Forme de setid.mat : \n")
    print("\ntrnid : \n")
    print(repartition['trnid'].shape)
    print("\ntstid : \n")
    print(repartition['tstid'].shape)
    print("\nvalid : \n")
    print(repartition['valid'].shape)

    print("Liste des etiquettes de setid.mat : \n")
    print("\ntrnid : \n")
    print(repartition['trnid'])
    print("\ntstid : \n")
    print(repartition['tstid'])
    print("\nvalid \n")
    print(repartition['valid'])

    print(f"L'image 49 correspond à : {(np.where(etiquette['labels'][0] == 49)[0][0]) + 1}")


if __name__ == "__main__":
    explorer()
