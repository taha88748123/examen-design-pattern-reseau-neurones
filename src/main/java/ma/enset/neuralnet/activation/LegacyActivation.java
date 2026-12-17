package ma.enset.neuralnet.activation;

/**
 * Ancienne interface d'activation (Adaptee) avec un contrat different de
 * celui utilise par les neurones.
 */
public interface LegacyActivation {
    double evaluate(double value);

    double slopeAt(double value);
}
