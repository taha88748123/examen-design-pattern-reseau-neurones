package ma.enset.neuralnet.core;

import ma.enset.neuralnet.activation.Activation;
import ma.enset.neuralnet.activation.Identity;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Objects;
import java.util.Random;

/**
 * Patron Builder (amelioration) : construit un reseau de neurones dense
 * (entierement connecte) couche par couche.
 */
public final class DenseNetworkBuilder {

    private final List<List<Activation>> hiddenLayers = new ArrayList<>();
    private final int inputs;
    private final long seed;

    public DenseNetworkBuilder(int inputs, long seed) {
        if (inputs < 1) {
            throw new IllegalArgumentException("Il faut au moins une entree");
        }
        this.inputs = inputs;
        this.seed = seed;
    }

    public DenseNetworkBuilder hidden(int size, Activation activation) {
        hiddenLayers.add(repeat(size, activation));
        return this;
    }

    public DenseNetworkBuilder hidden(Activation... activations) {
        hiddenLayers.add(requireNonEmpty(List.of(activations)));
        return this;
    }

    public NeuralNetwork build(int outputs, Activation activation) {
        return buildWith(repeat(outputs, activation));
    }

    public NeuralNetwork build(Activation... activations) {
        return buildWith(requireNonEmpty(List.of(activations)));
    }

    private NeuralNetwork buildWith(List<Activation> outputs) {
        List<Layer> layers = new ArrayList<>();
        Random random = new Random(seed);
        List<Neuron> inputNeurons = new ArrayList<>();
        for (int i = 0; i < inputs; i++) {
            inputNeurons.add(new Neuron(new Identity()));
        }
        layers.add(new Layer(LayerType.INPUT, inputNeurons));
        for (List<Activation> hidden : hiddenLayers) {
            append(layers, LayerType.HIDDEN, hidden, random);
        }
        append(layers, LayerType.OUTPUT, outputs, random);
        return new NeuralNetwork(layers);
    }

    private static void append(List<Layer> layers, LayerType type,
                               List<Activation> activations, Random random) {
        List<Neuron> previous = layers.get(layers.size() - 1).neurons();
        List<Neuron> neurons = new ArrayList<>();
        for (Activation activation : activations) {
            neurons.add(new Neuron(activation));
        }
        for (Neuron neuron : neurons) {
            for (Neuron source : previous) {
                neuron.connectFrom(source, random.nextDouble() / previous.size());
            }
        }
        layers.add(new Layer(type, neurons));
    }

    private static List<Activation> repeat(int size, Activation activation) {
        if (size < 1) {
            throw new IllegalArgumentException("Une couche doit contenir au moins un neurone");
        }
        return Collections.nCopies(size, Objects.requireNonNull(activation, "activation"));
    }

    private static List<Activation> requireNonEmpty(List<Activation> activations) {
        if (activations.isEmpty()) {
            throw new IllegalArgumentException("Une couche doit contenir des neurones");
        }
        for (Activation activation : activations) {
            Objects.requireNonNull(activation, "activation");
        }
        return activations;
    }
}
