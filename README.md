# Examen Design Pattern – Réseau de Neurones Artificiels

> Énoncé : `Examen Design Pattern.pdf` (Pr. Mohamed YOUSSFI, ENSET Mohammedia).
> Traite également la **Partie 2 de l'Activité Pratique N°4**.
> Inspiré des dépôts `examen-reseau-de-neurone` et `examen-blanc-v2` de charly-zoungrana.

## 1. Diagramme de classes

![Diagramme de classes](docs/diagramme-classes.png)

## 2. Réponse aux conditions de l'énoncé

| Condition | Pattern | Implémentation |
|---|---|---|
| **a.** Famille de fonctions d'activation encapsulées et interchangeables dans les neurones | **Strategy** | Interface `Activation` (`apply`, `derivative`) ; `Identity`, `Sigmoid` ; `Neuron` détient une `Activation`. `Softmax` est une stratégie vectorielle (scores → probabilités) pour la couche de sortie. |
| **b.** Adapter une ancienne fonction d'activation | **Adapter** | `LegacyActivation` (`evaluate`, `slopeAt`) ← `LegacyTanh` ; `ActivationAdapter implements Activation` enveloppe une `LegacyActivation` et traduit `apply`/`derivative`. |
| **c.** États Construction, Training, Trained ; `fit`, `train`, `predict` | **State** | `NetworkState` (énumération à méthodes) : `CONSTRUCTION --fit()--> READY (exécution/arrêt) --train()--> TRAINING --> TRAINED --predict()--> TRAINED`. Toute opération non autorisée lève `IllegalStateException`. |
| **d.** Notification des composants dépendants lors d'un changement d'état | **Observer** | `NetworkObserver.onStateChanged(prev, current)` ; `NeuralNetwork.observe(...)` ; `Dashboard` collecte les statistiques (visites par état, historique des transitions). |
| **e.** Aspect de journalisation de toutes les méthodes | **AOP AspectJ** | `LoggingAspect` (`@Around`) journalise `Entree`, `Sortie` et durée de toutes les méthodes des packages `core` et `activation` (niveau `INFO` pour l'API publique de `NeuralNetwork`, `FINE` pour les méthodes internes afin de ne pas saturer la console pendant l'entraînement). |
| **f.** Aspect de sécurisation de l'application | **AOP AspectJ** | `@SecuredBy(roles = {...})` sur `fit`/`train` (`TRAINER`) et `predict` (`TRAINER`, `READER`) ; `SecurityContext` (authentification login/mot de passe, rôles `ThreadLocal`) ; `SecurityAspect` (`@Before`). Comptes : `trainer / train123` (TRAINER, READER), `reader / read123` (READER). |

### Cycle de vie (State)

```text
CONSTRUCTION ──fit()──▶ READY ──train()──▶ TRAINING ──(fin)──▶ TRAINED ──predict()──▶ TRAINED
     │                    │                     │(échec : restauration des poids)
     └─ train/predict ✗   └─ predict ✗           └──────────────▶ READY
```

- `fit()` valide la topologie (couche d'entrée, couches cachées, couche de sortie,
  connexions complètes entre couches successives).
- `train()` vérifie dimensions et paramètres **avant** toute transition ; en cas
  d'échec pendant l'entraînement (gradient non fini...), les poids initiaux sont
  restaurés et l'état revient à `READY`.
- Connexions : poids `W ∈ [0, 1]` borné après chaque mise à jour (descente de gradient
  par rétropropagation `S = Σ Xi·Wi`, `delta` sur les couches cachées et la sortie).

## 3. Améliorations (question 4)

- **Builder** : `DenseNetworkBuilder` construit un réseau dense (entrées, couches
  cachées avec fonctions d'activation, sortie) avec graine aléatoire reproductible.
- **Softmax stable** : soustraction du maximum avant exponentielle.
- **Robustesse** : validation des dimensions/valeurs finies, copie défensive des
  entrées, rollback des poids, observateurs isolés des exceptions.
- **Tests étendus** : 9 tests JUnit 5 (cycle de vie, observateurs, apprentissage,
  deux couches cachées, dimensions, bornage, rollback, adapter, softmax, sécurité, logs).

## 4. Structure

```text
Examen_Design_Pattern_Reseau_Neurones/
├── pom.xml
├── README.md
├── docs/diagramme-classes.png
└── src
    ├── main/java/ma/enset/neuralnet
    │   ├── Main.java
    │   ├── activation/ (Activation, Identity, Sigmoid, Softmax, LegacyActivation, LegacyTanh, ActivationAdapter)
    │   ├── core/ (NeuralNetwork, NetworkState, NetworkObserver, Dashboard, DenseNetworkBuilder, Layer, LayerType, Neuron, Connection)
    │   └── aspect/ (SecuredBy, SecurityContext, SecurityAspect, LoggingAspect)
    └── test/java/ma/enset/neuralnet/core/NeuralNetworkTest.java
```

## 5. Exécution et tests

```bash
mvn test

mvn compile
java -Dfile.encoding=UTF-8 -cp "target/classes;%USERPROFILE%/.m2/repository/org/aspectj/aspectjrt/1.9.22.1/aspectjrt-1.9.22.1.jar" ^
     ma.enset.neuralnet.Main
```

Sortie clé de la démonstration (réseau 3 → 5 → 2, graine 42) :

```text
Etat initial : CONSTRUCTION
Appel anonyme refuse (Acces refuse : role requis TRAINER)
Etat : CONSTRUCTION -> READY
Apres logout, train() refuse (Acces refuse : role requis TRAINER)
Etat : READY -> TRAINING
Etat : TRAINING -> TRAINED
Predictions apres entrainement :
  [0.0, 0.0, 0.0] -> [0.0000, 0.0000] (cible [0.0, 0.0])
  [1.0, 0.0, 0.0] -> [0.4000, 0.1000] (cible [0.4, 0.1])
  [0.0, 1.0, 0.0] -> [0.2000, 0.6000] (cible [0.2, 0.6])
  [0.0, 0.0, 1.0] -> [0.1000, 0.3000] (cible [0.1, 0.3])
=== Tableau de bord du reseau ===
Visites TRAINING : 1
Visites TRAINED  : 1
Transitions      : [CONSTRUCTION -> READY, READY -> TRAINING, TRAINING -> TRAINED]
LegacyTanh via adaptateur : tanh(0.5) = 0.4621, derivee = 0.7864
Softmax([2.0, 1.0, 0.1]) = [0.6590, 0.2424, 0.0986]
```
