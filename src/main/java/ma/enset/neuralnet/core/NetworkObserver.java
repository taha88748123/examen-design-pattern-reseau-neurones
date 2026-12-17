package ma.enset.neuralnet.core;

/**
 * Observateur du reseau (patron Observer) : notifie a chaque changement
 * d'etat (tableau de bord, affichage, ...).
 */
@FunctionalInterface
public interface NetworkObserver {
    void onStateChanged(NetworkState previous, NetworkState current);
}
