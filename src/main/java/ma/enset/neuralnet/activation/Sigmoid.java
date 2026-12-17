package ma.enset.neuralnet.activation;

/**
 * Sigmoide : f(x) = 1 / (1 + exp(-x)), f'(x) = f(x) * (1 - f(x)).
 */
public final class Sigmoid implements Activation {
    @Override
    public double apply(double x) {
        return 1.0 / (1.0 + Math.exp(-x));
    }

    @Override
    public double derivative(double x) {
        double y = apply(x);
        return y * (1.0 - y);
    }
}
