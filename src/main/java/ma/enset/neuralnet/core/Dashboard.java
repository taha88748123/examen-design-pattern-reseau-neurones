package ma.enset.neuralnet.core;

import java.util.ArrayList;
import java.util.EnumMap;
import java.util.List;
import java.util.Map;

/**
 * Tableau de bord : observateur qui collecte des statistiques sur les
 * transitions d'etat du reseau.
 */
public final class Dashboard implements NetworkObserver {

    private final Map<NetworkState, Integer> transitions = new EnumMap<>(NetworkState.class);
    private final List<String> historique = new ArrayList<>();

    @Override
    public synchronized void onStateChanged(NetworkState previous, NetworkState current) {
        transitions.merge(current, 1, Integer::sum);
        historique.add(previous + " -> " + current);
    }

    public synchronized int visites(NetworkState state) {
        return transitions.getOrDefault(state, 0);
    }

    public synchronized int nombreTransitions() {
        return historique.size();
    }

    public synchronized List<String> historique() {
        return List.copyOf(historique);
    }

    public synchronized void afficher() {
        System.out.println("=== Tableau de bord du reseau ===");
        System.out.println("Visites TRAINING : " + visites(NetworkState.TRAINING));
        System.out.println("Visites TRAINED  : " + visites(NetworkState.TRAINED));
        System.out.println("Transitions      : " + historique);
    }
}
