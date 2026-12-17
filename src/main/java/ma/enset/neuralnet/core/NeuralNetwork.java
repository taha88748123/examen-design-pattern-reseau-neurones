package ma.enset.neuralnet.core;

import ma.enset.neuralnet.aspect.SecuredBy;

import java.util.ArrayList;
import java.util.List;
import java.util.Objects;
import java.util.logging.Level;
import java.util.logging.Logger;

/**
 * Reseau de neurones artificiels :
 * - State : le comportement depend de l'etat courant (CONSTRUCTION, READY,
 *   TRAINING, TRAINED)
 * - Observer : notifie les observateurs (tableau de bord) a chaque transition
 * - Strategy : les fonctions d'activation des neurones sont interchangeables
 * - AOP : methodes protegees par @SecuredBy (securite) et journalisees
 */
public final class NeuralNetwork {

    private static final Logger LOGGER = Logger.getLogger(NeuralNetwork.class.getName());

    private final List<Layer> layers;
    private final List<Connection> connections;
    private final List<NetworkObserver> observers = new ArrayList<>();
    private volatile NetworkState state = NetworkState.CONSTRUCTION;

    NeuralNetwork(List<Layer> layers) {
        this.layers = List.copyOf(Objects.requireNonNull(layers, "layers"));
        if (this.layers.size() < 2) {
            throw new IllegalArgumentException("Un reseau exige au moins une couche d'entree et une couche de sortie");
        }
        List<Connection> all = new ArrayList<>();
        for (Layer layer : this.layers) {
            for (Neuron neuron : layer.neurons()) {
                all.addAll(neuron.incoming());
            }
        }
        this.connections = List.copyOf(all);
    }

    public NetworkState state() {
        return state;
    }

    public synchronized void observe(NetworkObserver observer) {
        observers.add(Objects.requireNonNull(observer, "observer"));
    }

    /** Construction -> Execution (READY) : valide la topologie du reseau. */
    @SecuredBy(roles = {"TRAINER"})
    public void fit() {
        state.fit(this);
    }

    /** READY -> TRAINING -> TRAINED : entraine le reseau par retropropagation. */
    @SecuredBy(roles = {"TRAINER"})
    public void train(double[][] inputs, double[][] targets, int epochs, double rate) {
        state.train(this, inputs, targets, epochs, rate);
    }

    /** Prediction (autorigee uniquement dans l'etat TRAINED). */
    @SecuredBy(roles = {"TRAINER", "READER"})
    public double[] predict(double[] input) {
        return state.predict(this, input);
    }

    // ------------------------------------------------------------------
    // Mecanique interne (appelee par les etats)
    // ------------------------------------------------------------------

    void validateTopology() {
        if (layers.get(0).type() != LayerType.INPUT) {
            throw new IllegalStateException("La premiere couche doit etre une couche d'entree");
        }
        Layer last = layers.get(layers.size() - 1);
        if (last.type() != LayerType.OUTPUT) {
            throw new IllegalStateException("La derniere couche doit etre une couche de sortie");
        }
        List<Neuron> previous = List.of();
        for (int i = 0; i < layers.size(); i++) {
            Layer layer = layers.get(i);
            boolean expectedType = (i == 0) ? layer.type() == LayerType.INPUT
                    : (i == layers.size() - 1) ? layer.type() == LayerType.OUTPUT
                    : layer.type() == LayerType.HIDDEN;
            if (!expectedType) {
                throw new IllegalStateException("Type de couche invalide a la position " + i);
            }
            if (i > 0) {
                for (Neuron neuron : layer.neurons()) {
                    if (neuron.incoming().size() != previous.size()) {
                        throw new IllegalStateException("Le reseau doit etre entierement connecte");
                    }
                    for (Connection connection : neuron.incoming()) {
                        if (!previous.contains(connection.source())) {
                            throw new IllegalStateException("Connexion provenant d'une autre couche");
                        }
                    }
                }
            } else {
                for (Neuron neuron : layer.neurons()) {
                    if (!neuron.incoming().isEmpty()) {
                        throw new IllegalStateException("La couche d'entree ne doit pas avoir de connexions entrantes");
                    }
                }
            }
            previous = layer.neurons();
        }
    }

    void runTraining(double[][] inputs, double[][] targets, int epochs, double rate) {
        if (inputs == null || targets == null || inputs.length == 0 || inputs.length != targets.length) {
            throw new IllegalArgumentException("Il faut une cible pour chaque entree d'entrainement");
        }
        if (epochs < 1 || !Double.isFinite(rate) || rate <= 0) {
            throw new IllegalArgumentException("Parametres d'entrainement invalides");
        }
        int largeurEntree = layers.get(0).neurons().size();
        int largeurSortie = layers.get(layers.size() - 1).neurons().size();
        double[][] samples = copierVecteurs(inputs, largeurEntree);
        double[][] expected = copierVecteurs(targets, largeurSortie);

        double[] initialWeights = connections.stream().mapToDouble(Connection::weight).toArray();
        boolean complete = false;
        try {
            transitionTo(NetworkState.TRAINING);
            for (int epoch = 0; epoch < epochs; epoch++) {
                for (int sample = 0; sample < samples.length; sample++) {
                    forward(samples[sample]);
                    backward(expected[sample]);
                    for (Connection connection : connections) {
                        connection.update(rate);
                    }
                }
            }
            complete = true;
        } finally {
            if (!complete) {
                // Restaure les poids et revient a l'etat READY (arret) en cas d'echec
                for (int i = 0; i < connections.size(); i++) {
                    connections.get(i).setWeight(initialWeights[i]);
                }
                transitionTo(NetworkState.READY);
            }
        }
        transitionTo(NetworkState.TRAINED);
    }

    double[] forward(double[] input) {
        int largeurEntree = layers.get(0).neurons().size();
        if (input == null || input.length != largeurEntree) {
            throw new IllegalArgumentException("Dimension attendue pour l'entree : " + largeurEntree);
        }
        double[] copie = input.clone();
        for (double value : copie) {
            if (!Double.isFinite(value)) {
                throw new IllegalArgumentException("Les valeurs d'entree doivent etre finies");
            }
        }
        List<Neuron> first = layers.get(0).neurons();
        for (int i = 0; i < copie.length; i++) {
            first.get(i).output = copie[i];
        }
        for (int i = 1; i < layers.size(); i++) {
            for (Neuron neuron : layers.get(i).neurons()) {
                neuron.evaluate();
            }
        }
        return layers.get(layers.size() - 1).neurons().stream()
                .mapToDouble(neuron -> neuron.output)
                .toArray();
    }

    private void backward(double[] target) {
        List<Neuron> output = layers.get(layers.size() - 1).neurons();
        for (int i = 0; i < output.size(); i++) {
            Neuron neuron = output.get(i);
            neuron.backpropagate(neuron.output - target[i]);
        }
        for (int i = layers.size() - 2; i > 0; i--) {
            for (Neuron neuron : layers.get(i).neurons()) {
                neuron.delta = 0;
            }
            for (Neuron next : layers.get(i + 1).neurons()) {
                for (Connection connection : next.incoming()) {
                    connection.source().delta += connection.weight() * next.delta;
                }
            }
            for (Neuron neuron : layers.get(i).neurons()) {
                neuron.backpropagate(neuron.delta);
            }
        }
    }

    void transitionTo(NetworkState next) {
        NetworkState previous = state;
        state = next;
        for (NetworkObserver observer : List.copyOf(observers)) {
            try {
                observer.onStateChanged(previous, next);
            } catch (RuntimeException exception) {
                LOGGER.log(Level.WARNING, "Echec de notification d'un observateur", exception);
            }
        }
    }

    private static double[][] copierVecteurs(double[][] vectors, int width) {
        double[][] copie = new double[vectors.length][];
        for (int i = 0; i < vectors.length; i++) {
            copie[i] = copierVecteur(vectors[i], width);
        }
        return copie;
    }

    private static double[] copierVecteur(double[] vector, int width) {
        if (vector == null || vector.length != width) {
            throw new IllegalArgumentException("Dimension attendue : " + width);
        }
        double[] copie = vector.clone();
        for (double value : copie) {
            if (!Double.isFinite(value)) {
                throw new IllegalArgumentException("Les valeurs doivent etre finies");
            }
        }
        return copie;
    }
}
