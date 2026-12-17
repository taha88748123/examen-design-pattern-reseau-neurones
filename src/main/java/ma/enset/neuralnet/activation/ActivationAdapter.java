package ma.enset.neuralnet.activation;

import java.util.Objects;

/**
 * Patron Adapter (objet) : adapte une LegacyActivation au contrat Activation
 * attendu par les neurones.
 */
public final class ActivationAdapter implements Activation {

    private final LegacyActivation legacy;

    public ActivationAdapter(LegacyActivation legacy) {
        this.legacy = Objects.requireNonNull(legacy, "legacy");
    }

    @Override
    public double apply(double x) {
        return legacy.evaluate(x);
    }

    @Override
    public double derivative(double x) {
        return legacy.slopeAt(x);
    }
}
