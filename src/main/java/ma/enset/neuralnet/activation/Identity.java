package ma.enset.neuralnet.activation;

public final class Identity implements Activation {
    @Override
    public double apply(double x) {
        return x;
    }

    @Override
    public double derivative(double x) {
        return 1.0;
    }
}
