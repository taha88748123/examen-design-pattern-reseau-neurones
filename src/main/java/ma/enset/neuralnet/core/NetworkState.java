package ma.enset.neuralnet.core;

/**
 * Patron State : chaque etat definit les operations autorisees sur le reseau.
 *
 * Cycle de vie :
 *   CONSTRUCTION --fit()--> READY (Execution / Arret)
 *   READY --train()--> TRAINING --> TRAINED
 *   TRAINED --predict()--> (reste TRAINED)
 */
public enum NetworkState {

    CONSTRUCTION {
        @Override
        void fit(NeuralNetwork network) {
            network.validateTopology();
            network.transitionTo(READY);
        }
    },
    READY {
        @Override
        void train(NeuralNetwork network, double[][] inputs, double[][] targets,
                   int epochs, double rate) {
            network.runTraining(inputs, targets, epochs, rate);
        }
    },
    TRAINING,
    TRAINED {
        @Override
        double[] predict(NeuralNetwork network, double[] input) {
            return network.forward(input);
        }
    };

    void fit(NeuralNetwork network) {
        throw unavailable("fit");
    }

    void train(NeuralNetwork network, double[][] inputs, double[][] targets,
               int epochs, double rate) {
        throw unavailable("train");
    }

    double[] predict(NeuralNetwork network, double[] input) {
        throw unavailable("predict");
    }

    private IllegalStateException unavailable(String operation) {
        return new IllegalStateException(operation + "() indisponible dans l'etat " + this);
    }
}
