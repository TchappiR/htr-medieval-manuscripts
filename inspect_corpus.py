"""
Script d'inspection rapide du corpus CATMuS Medieval.

Charge UN seul exemple en streaming (sans télécharger tout le dataset)
pour découvrir les noms de colonnes réels et le contenu d'un exemple.

À lancer une seule fois pour adapter le code de chargement.

Utilisation :
    poetry run python inspect_corpus.py
"""

from datasets import load_dataset


def main() -> None:
    print("Connexion à HuggingFace et chargement d'un échantillon CATMuS...\n")

    # streaming=True : ne télécharge pas tout, lit à la volée
    ds = load_dataset("CATMuS/medieval", split="train", streaming=True)

    # On prend le tout premier exemple
    premier = next(iter(ds))

    print("=" * 50)
    print("COLONNES DISPONIBLES :")
    print("=" * 50)
    for nom_colonne, valeur in premier.items():
        type_valeur = type(valeur).__name__
        # On évite d'afficher l'image entière (objet binaire)
        if nom_colonne in ("im", "image"):
            apercu = f"<image {type_valeur}>"
        else:
            apercu = str(valeur)[:80]
        print(f"  {nom_colonne:20s} ({type_valeur:10s}) : {apercu}")

    print("\n" + "=" * 50)
    print("EXEMPLE DE TRANSCRIPTION :")
    print("=" * 50)
    # On cherche la colonne texte
    for cle in ("text", "transcription"):
        if cle in premier:
            print(f"  {premier[cle]}")
            break


if __name__ == "__main__":
    main()
