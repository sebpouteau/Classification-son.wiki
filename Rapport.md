# Classification sonore
Projet traitement du son - Master 2 - 2017

## Introduction

Le but de ce projet est de pouvoir classifier le genre musical d'une musique, nous devons pouvoir reconnaître les genres suivant:
- Classical
- Electronic
- Folk
- Hip-Hop
- WorldMusic
- Experimental
- Pop
- Rock

Nous pouvons utiliser la technologie, et les méthodes que nous souhaitons pour réaliser ce projet.

J'ai choisi d'utiliser le python comme langage et utiliser:
- tensorflow : bibliothèque utile pour créer des réseaux de neurones sous python
- Librosa : Bibliothèque permettant d'extraire des informations à partir d'un fichier sonore


## Extraction des features

Dans ce projet, nous avions deux ensembles de musiques
- Ensemble de tests composé de 4000 musiques, avec 2 musiques corrompues  
  - 133297
  - 105247
  - 126981
- Ensemble d’évaluation composé de 4008 musiques, avec 2 musiques corrompues 
  - ​098559
  - ​098571


Pour l'ensemble de tests, nous possédons les classes correspondant à chaque musique.

La première étape est de pouvoir extraire des informations des fichiers sonores (une série de descripteurs) pour permettre ensuite de les utiliser pour l'apprentissage.
L'extraction d'information avec Librosa est assez coûteuse en temps. J'ai donc choisi d'extraire un maximum d'information en une seule fois et de les sauvegarder. (Il a fallu 8 heures d'exécution pour obtenir toutes les informations des 8000 musiques).


Voici les informations que j'ai extraites:
- mfcc
- chroma_stft
- melspectrogram
- contrast
- tonnetz
- spectral_contrast
- spectral_rolloff
- tempogram
- poly_features

Pour plus de détail, voir la documentation [ici](https://librosa.github.io/librosa/feature.html).

Vous pourrez trouver directement les fichiers d'information dans Data/Res/. 

## Classification

Le but de cette partie est de pouvoir déterminer le genre d'une musique, maintenant que nous avons nos information issus des fichier. nous appelerons par la suite ces informations des features.

J'ai choisit tout d'abord une approche par réseau de neurones, même la quantité de donnée n'est pas très important. 


### Classification par réseau de neurones

Première étape, pour pouvoir faire de l’apprentissage il nous faut un ensemble de train et un ensemble de Test, ces deux ensemble doit être complétement disjoint et doivent être plus ou moins équilibrer pour ne pas biaiser les résultats.

J'ai donc écrit une fonction permettant depuis un ensemble E, d'extraire une ensemble de Train et de Test. cette fonction permet de définir la taille des deux ensemble. Dans ce projet, j'ai utiliser 7/8 de l’ensemble pour le train et 1/8 de l ensemble pour les Tests.


Le principe du réseau de neurones c'est qu'on lui donne l'ensemble de Train, il essaye de déterminer des coefficient sur chacun de ses neurones, puis s'exécute sur la partie de tests. Il va ainsi déterminé le pourcentage de réussite et l'erreur commise. Il va se servir de ses information pour modifier les poids de ses nœuds. Cette suite d'opération est appelé époque. Nous allons donc effectuer N époque pour converger vers un résultat convenable.


Pour le réseau que j'utilise est composé de 2 couches, le nombre de neurones qui compose chaque couche a été choisi après plusieurs tests. 



### Classification par KNN

Pour voir la différence avec d'autre méthode, j'ai décidé d'utiliser une classification KNN. Le principe d'une classification KNN est très simple, pour chaque élément, il regarde les K voisins les plus proche et ainsi détermine la classe de l'élément.

Comme précédemment, il faut déterminer quelle feature nous allons utiliser afin d'obtenir de bon résultat. Le réglage supplémentaire à régler est le nombre de voisins considérer pour la décision.




### Optimisation des résultats

Les résultats obtenus par les deux méthodes utilisés ne sont pas convainquent. Cependant,pour optimiser les résultats




## Conclusion


Les résultats maximales atteints sur le test Kaggle est de:
- 57% pour la partie public
- 55% pour la partie privé

Ces résultats ne sont pas satisfaisants comparer au résultat normalement atteint lors d'utilisation de réseau de neurones (au dessus des 90%). Il serait intéressant d'essayer d'autre approche comme des réseau de neurones conventionnel (CNN), ou des approche plus basique comme le SVM, pour observer les différences de résultats.

Une augmentation du nombre d’échantillon pour l'ensemble d'entrainement permettrait peu être également d'augmenté les performances. 


## pour aller plus loin

### classification par réseau de neurones binaire


## Retour sur le projet

- Points possitif de ce projet
  -  Manipuler les réseau de neurones. Je trouve cela fort intéressent, car de nos jours, ils prennent de plus en plus d'importance, mais nous ne les abordons que de façon théorique. 
  - Liberté sur les technologie a utiliser
  - Le principe de concours sur Kaggle était intéressant.

- Points négatifs
  - Un manque de connaissance sur les réseaux de neurones, il serait intéressent de faire un ou plusieurs TP (par exemple en ACID master 1) sur Tensorflow par exemple pour permettre de comprendre vraiment à quoi sert tout les paramètre et leurs importances.
  - Le nombre de sousmission sur Kaggle, il faudrait l'augmenté à une dizaine par jour, car dès que l'on veux tester différents paramétré, nous sommes vite bloqué.

Dans la globalité, je trouve que ceci est un très bon projet car il nous permet à la fois d'apprendre à manipuler des classifcateur et également se documenté sur ce qui caractérise un genre musical.


