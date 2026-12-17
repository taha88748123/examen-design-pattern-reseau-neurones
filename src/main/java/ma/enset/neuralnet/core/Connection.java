package ma.enset.neuralnet.core;

import java.util.Objects;

/**
 * Connexion orientee d'un neurone source vers un neurone destination,
 * ponderee par un poids W dans [0, 1].
 */
final class Connection {

    private final Neuron source;
    private final Neuron destination;
    private double weight;

    Connection(Neuron source, Neuron destination, double weight) {
        setWeight(weight);
        this.source = Objects.requireNonNull(source, "source");
        this.destination = Objects.requireNonNull(destination, "destination");
    }

    Neuron source() {
        return source;
    }

    Neuron destination() {
        return destination;
    }

    double weight() {
        return weight;
    }

    void setWeight(double weight) {
        if (!(weight >= 0.0 && weight <= 1.0)) {
            throw new IllegalArgumentException("Le poids doit appartenir a [0, 1]");
        }
        this.weight = weight;
    }

    /** Descente de gradient bornee dans [0, 1]. */
    void update(double rate) {
        double next = weight - rate * destination.delta * source.output;
        setWeight(Math.max(0.0, Math.min(1.0, next)));
    }
}
