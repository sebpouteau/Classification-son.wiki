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
- mfcc              (40 echantillons)
- chroma_stft       (12 échantillons)
- melspectrogram    (128 échantillons)
- contrast          (7 échantillons)
- tonnetz           (6 échantillons)
- spectral_contrast (1 échantillons)
- spectral_rolloff  (1 échantillons)
- tempogram         (384 échantillons)
- poly_features     (2 échantillons)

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


[[image/fig1.jpg]]
Dans cette image nous avons fait varier le nombre de features utilisé


[[image/fig2.jpg]]
Voici une partie des tests effectué, 
- c1 = nombre de neurones sur la première couche
- c2 = nombre de neurones sur la deuxième couche
- f = les features utilisé


Nous pouvons constaté grace à ces tests que les feature les plus utile sont les 52 premier échantillons à savoir la MFCC avec le chroma_stft. Par la suite, nous utiliserons uniquement ces features.

Nous pouvons constater que les résultats sont très similaire mais ne dépasse pas les 50% de réussite. L'augmentation et diminution du nombre de neurone par couche change un peu les résultats. 

Les 3 meilleur configurations sont1. 1. :
1. couche 1 : 1200, couche 2 : 600 
2. couche 1 : 500, couche 2 : 300
3. couche 1 : 800, couche 2 : 400


### Classification par KNN

Pour voir la différence avec d'autre méthode, j'ai décidé d'utiliser une classification KNN. Le principe d'une classification KNN est très simple, pour chaque élément, il regarde les K voisins les plus proche et ainsi détermine la classe de l'élément.

|Nombre de voisins pris en compte | 52 échantillons | 192 échantillons|
|:-: |:-: | :-:|
|1 | ​0.3861584754262773 | ​0.43229689067201366|
|5 | ​0.44734202607823204| ​0.44734202607823204 |
|10 | ​0.44834503510531326 | ​0.47241725175526267 |
|15 | ​0.45937813440320674 | ​0.45636910732196306 |
|20 | ​0.45636910732196306 | **​0.4774322968906688** |
|25 | ​0.438314944834501 | ​0.43931795386158223 |
|30 | ​0.4543630892678006 | ​0.43530591775325733 |
|35 | **​0.47943831494483125** | ​0.4663991975927753 |
|40 | ​0.45235707121363816 | ​0.47141424272818144 |


Comme précédemment, il faut déterminer quelle feature nous allons utiliser afin d'obtenir de bon résultat. Le réglage supplémentaire à régler est le nombre de voisins considérer pour la décision.


Comme précédemment, nous obtenons des résultat similaire en dessous des 50%. 

### Optimisation des résultats

Les résultats obtenus par les deux méthodes utilisés ne sont pas convainquent. Cependant, si nous comparons les résultats que nous donnent les différents réseaux et les KNN. (prise en compte des 3 meilleurs réseaux de neurone et des 2 meilleurs KNN). Nous pouvons constater qu'il produise des résultat complétement différents.

Voici un exemple de pourcentage de ressemblance entre plusieurs fichier générer:
- KNN 1 / KNN 2 : 61% de ressemblance
- KNN 1 / Réseau 1 : 51% de ressemblance
- ...

Donc chacune des méthodes indépendamment arrive a produire des résultat au alentour de 46%, mais si on les compare entre elle, elle se ressemble qu'a 55 % en moyenne. Grace à cette observation, j'ai choisi de mélanger tout les solution trouver par les différents réseaux.

Pour le mélange, si sur les 5 classes comparer 4 ou plus sont en d'accord sur une même classe alors cette classe est validé sinon je prend aléatoirement une des solutions les plus plausible.

cette méthode m'a permi d'augmenté considérablement mes résultat et ainsi atteindre quasiment les 60% de réussite.

Le problème de cette aproche c'est qu'elle demande d'entrainer plusieurs réseaux et est donc assez laborieuse.

De plus pour rappel, la séparation des ensembles repose sur de l'aléatoire, il faut donc des fois relancer sur plusieurs ensemble différent pour observer des améliorations. (Pour effectuer cette méthode il faut que tout les réseaux soit entrainer sur les même donnée).

## Conclusion


Les résultats maximales atteints sur le test Kaggle est de:
- 57% pour la partie public
- 55% pour la partie privé

Ces résultats ne sont pas satisfaisants comparer au résultat normalement atteint lors d'utilisation de réseau de neurones (au dessus des 90%). Il serait intéressant d'essayer d'autre approche comme des réseau de neurones conventionnel (CNN), ou des approche plus basique comme le SVM, pour observer les différences de résultats.

Une augmentation du nombre d’échantillon pour l'ensemble d'entrainement permettrait peu être également d'augmenté les performances. 


## Pour aller plus loin

### classification par réseau de neurones binaire

Je suis entrain de tester une nouvelle approche. Jusqu’à présent, j'essayais de faire de la classification multi-classes, et cela ne fonctionne pas vraiment. La méthode que je propose maintenant est d'essayer de classifier les classe de façon binaire, c'est a dire une classe contre toutes les autres pour savoir si oui ou non l’échantillon lui appartient. Il est peu être plus facile de séparer deux ensemble que de séparer 8 ensembles.

Actuellement, cette méthode est en cours de développement, mais voici quelque résultats obtenus lors de la séparation des différentes classes:
- Classe 1 vs all : 0.89286
- Classe 2 vs all : 0.67917
- Classe 3 vs all : 0.77239
- Classe 4 vs all : 0.75547
- Classe 5 vs all : 0.625
- Classe 6 vs all : 0.58647
- Classe 7 vs all : 0.56934
- Classe 8 vs all : 0.74615

Ces résultats sont encouragent. Ces valeurs nous montre que la classe 1 est séparable du reste, et que pour les classe 5, 6, 7 c'est assez difficile. Nous pourrions en tenir compte lors du choix de la classe dans la partie optimisation. 


## Retour sur le projet

- Points possitif de ce projet
  -  Manipuler les réseau de neurones. Je trouve cela fort intéressent, car de nos jours, ils prennent de plus en plus d'importance, mais nous ne les abordons que de façon théorique. 
  - Liberté sur les technologie a utiliser
  - Le principe de concours sur Kaggle était intéressant.

- Points négatifs
  - Un manque de connaissance sur les réseaux de neurones, il serait intéressent de faire un ou plusieurs TP (par exemple en ACID master 1) sur Tensorflow par exemple pour permettre de comprendre vraiment à quoi sert tout les paramètre et leurs importances.
  - Le nombre de sousmission sur Kaggle, il faudrait l'augmenté à une dizaine par jour, car dès que l'on veux tester différents paramétré, nous sommes vite bloqué.

Dans la globalité, je trouve que ceci est un très bon projet car il nous permet à la fois d'apprendre à manipuler des classifcateur et également se documenté sur ce qui caractérise un genre musical.


