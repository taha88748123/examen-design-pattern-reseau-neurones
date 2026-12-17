package ma.enset.neuralnet.activation;

import java.util.Arrays;

/**
 * Softmax : fonction d'activation vectorielle utilisee au niveau de la couche
 * de sortie. Elle transforme des scores en probabilites de somme 1.
 * Version numeriquement stable (soustraction du maximum).
 */
public final class Softmax {

    public double[] apply(double[] scores) {
        if (scores == null || scores.length == 0) {
            throw new IllegalArgumentException("Softmax exige au moins un score");
        }
        double max = Arrays.stream(scores).max().orElseThrow();
        double[] probabilites = new double[scores.length];
        double somme = 0.0;
        for (int i = 0; i < scores.length; i++) {
            if (!Double.isFinite(scores[i])) {
                throw new IllegalArgumentException("Les scores doivent etre finis");
            }
            probabilites[i] = Math.exp(scores[i] - max);
            somme += probabilites[i];
        }
        for (int i = 0; i < probabilites.length; i++) {
            probabilites[i] /= somme;
        }
        return probabilites;
    }
}
