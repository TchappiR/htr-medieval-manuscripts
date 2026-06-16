# Conventions de transcription

Ce fichier documente les choix éditoriaux du pipeline HTR.
Toute modification doit être validée par l'équipe et versionée dans Git.

## Niveau de transcription

**Semi-diplomatique** : on transcrit ce qui est écrit, avec développement
des abréviations marquées entre parenthèses. On ne corrige pas les graphies
archaïques ni les erreurs du copiste.

Exemple :
- Manuscrit : `le roy de fra(n)ce`
- Transcription : `le roy de france`

## Abréviations

- Les abréviations sont développées sans marquage typographique.
- Les mots abrégés courants (tildes, traits supra-linéaires) sont résolus
  selon le contexte linguistique et la base CREMMA.
- En cas d'ambiguïté non résolue → flag `needs_review: true`.

## Lacunes et zones illisibles

- Zone illisible courte (1–3 caractères) : `[...]`
- Zone illisible longue (>3 caractères) : `[lacune]`
- Trou physique dans le parchemin : `[†]`

## Casse

- Pas de normalisation de casse : on conserve les majuscules du manuscrit.
- Les majuscules ornées de début de paragraphe sont transcrites en majuscule.

## Caractères spéciaux médiévaux

- `ꝑ` (per), `ꝺ` (d rond), `ꝯ` (con) : conservés si dans la police Unicode.
- `ß` (lettre bête) : transcrit `s` ou `ss` selon contexte.
- `&` (et-ligature) : transcrit `et`.

## Ponctuation

- La ponctuation médiévale (point médian, pied-de-mouche) est conservée
  telle quelle si reconnaissable, ignorée sinon.

## Encodage

- UTF-8 obligatoire pour tous les fichiers de transcription.
- Normalisation Unicode NFC appliquée par `normaliser_transcription()`.

## Langue de référence

- Vieux français (XIe–XIVe s.) et moyen français (XIVe–XVIe s.).
- Pas de normalisation vers le français moderne.
