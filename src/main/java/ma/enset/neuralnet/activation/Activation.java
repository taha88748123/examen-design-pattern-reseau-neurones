package ma.enset.neuralnet.activation;

/**
 * Famille de fonctions d'activation (patron Strategy) : chaque fonction est
 * encapsulee et interchangeable au niveau des neurones.
 */
public interface Activation {
    double apply(double x);

    double derivative(double x);
}
