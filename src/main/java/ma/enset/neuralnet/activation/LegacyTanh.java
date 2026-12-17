package ma.enset.neuralnet.activation;

/**
 * Ancienne fonction d'activation (tangente hyperbolique) utilisant
 * l'interface LegacyActivation.
 */
public final class LegacyTanh implements LegacyActivation {
    @Override
    public double evaluate(double value) {
        return Math.tanh(value);
    }

    @Override
    public double slopeAt(double value) {
        double t = Math.tanh(value);
        return 1.0 - t * t;
    }
}
