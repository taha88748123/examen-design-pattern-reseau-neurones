package ma.enset.neuralnet.core;

import java.util.List;

/**
 * Couche du reseau : un type (entree, cachee, sortie) et ses neurones.
 */
public record Layer(LayerType type, List<Neuron> neurons) {
    public Layer {
        if (type == null) {
            throw new IllegalArgumentException("Le type de couche est obligatoire");
        }
        if (neurons == null || neurons.isEmpty()) {
            throw new IllegalArgumentException("Une couche doit contenir au moins un neurone");
        }
        neurons = List.copyOf(neurons);
    }
}
