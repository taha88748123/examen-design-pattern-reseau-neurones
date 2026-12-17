package ma.enset.neuralnet.core;

import ma.enset.neuralnet.activation.Activation;
import ma.enset.neuralnet.activation.ActivationAdapter;
import ma.enset.neuralnet.activation.Identity;
import ma.enset.neuralnet.activation.LegacyTanh;
import ma.enset.neuralnet.activation.Sigmoid;
import ma.enset.neuralnet.activation.Softmax;
import ma.enset.neuralnet.aspect.LoggingAspect;
import ma.enset.neuralnet.aspect.SecurityContext;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.List;
import java.util.logging.Handler;
import java.util.logging.Level;
import java.util.logging.LogRecord;
import java.util.logging.Logger;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class NeuralNetworkTest {

    private static final double[][] INPUTS = {{1}};
    private static final double[][] TARGETS = {{0.75}};

    @AfterEach
    void fermerSession() {
        SecurityContext.logout();
    }

    private static void enTantQue(String utilisateur, String motDePasse, Runnable action) {
        SecurityContext.authenticate(utilisateur, motDePasse);
        try {
            action.run();
        } finally {
            SecurityContext.logout();
        }
    }

    private static double[] predire(NeuralNetwork network, double[] input) {
        SecurityContext.authenticate("reader", "read123");
        try {
            return network.predict(input);
        } finally {
            SecurityContext.logout();
        }
    }

    private static NeuralNetwork linearNetwork() {
        return new DenseNetworkBuilder(1, 42).build(1, new Identity());
    }

    private static void entrainer(NeuralNetwork network) {
        enTantQue("trainer", "train123", () -> {
            if (network.state() == NetworkState.CONSTRUCTION) {
                network.fit();
            }
            network.train(INPUTS, TARGETS, 500, 0.2);
        });
    }

    @Test
    void respecteLeCycleDeVieEtNotifieLesObservateurs() {
        NeuralNetwork network = linearNetwork();
        List<NetworkState> visites = new ArrayList<>();
        Dashboard dashboard = new Dashboard();
        network.observe(dashboard);
        network.observe((previous, current) -> {
            assertEquals(current, network.state());
            if (current == NetworkState.TRAINING) {
                // Pendant TRAINING, predict() est interdit par l'etat (le role est present)
                assertThrows(IllegalStateException.class, () -> network.predict(INPUTS[0]));
            }
            visites.add(current);
        });

        assertEquals(NetworkState.CONSTRUCTION, network.state());
        // Dans CONSTRUCTION, fit() est la seule operation possible
        enTantQue("trainer", "train123", () -> {
            assertThrows(IllegalStateException.class, () -> network.train(INPUTS, TARGETS, 1, 0.1));
            assertThrows(IllegalStateException.class, () -> network.predict(INPUTS[0]));
            network.fit();
            assertEquals(NetworkState.READY, network.state());
            network.train(INPUTS, TARGETS, 500, 0.2);
        });

        assertEquals(List.of(NetworkState.READY, NetworkState.TRAINING, NetworkState.TRAINED), visites);
        assertEquals(1, dashboard.visites(NetworkState.TRAINING));
        assertEquals(1, dashboard.visites(NetworkState.TRAINED));
        assertEquals(3, dashboard.nombreTransitions());
        assertArrayEquals(new double[]{0.75}, predire(network, INPUTS[0]), 1e-9);

        // Une fois TRAINED, fit() et train() ne sont plus disponibles
        enTantQue("trainer", "train123", () -> {
            assertThrows(IllegalStateException.class, network::fit);
            assertThrows(IllegalStateException.class, () -> network.train(INPUTS, TARGETS, 1, 0.1));
        });
    }

    @Test
    void propageATraversDeuxCouchesCachees() {
        NeuralNetwork network = new DenseNetworkBuilder(1, 42)
                .hidden(2, new Identity())
                .hidden(2, new Identity())
                .build(1, new Identity());
        entrainer(network);
        assertArrayEquals(new double[]{0.75}, predire(network, INPUTS[0]), 1e-7);
    }

    @Test
    void valideLesDimensionsEtLOrdreDesOperations() {
        NeuralNetwork network = linearNetwork();

        // predict refuse en CONSTRUCTION
        assertThrows(IllegalStateException.class, () -> predire(network, INPUTS[0]));

        enTantQue("trainer", "train123", () -> {
            network.fit();
            // mauvaises dimensions -> IllegalArgumentException et etat inchange
            assertThrows(IllegalArgumentException.class,
                    () -> network.train(new double[][]{{1, 2}}, TARGETS, 1, 0.1));
            assertEquals(NetworkState.READY, network.state());
            assertThrows(IllegalArgumentException.class,
                    () -> network.train(INPUTS, TARGETS, 0, 0.1));
            assertThrows(IllegalArgumentException.class,
                    () -> network.train(INPUTS, TARGETS, 1, -0.5));
            assertEquals(NetworkState.READY, network.state());
        });

        entrainer(network);
        assertThrows(IllegalArgumentException.class, () -> predire(network, new double[]{1, 2}));
        assertThrows(IllegalArgumentException.class, () -> predire(network, new double[]{Double.NaN}));
    }

    @Test
    void borneLesPoidsDansIntervalleZeroUn() {
        NeuralNetwork network = linearNetwork();
        enTantQue("trainer", "train123", () -> {
            network.fit();
            network.train(INPUTS, new double[][]{{10}}, 1, 1);
        });
        assertArrayEquals(new double[]{1}, predire(network, INPUTS[0]), 0);
        assertThrows(IllegalArgumentException.class, () -> new Connection(null, null, -0.1));
        assertThrows(IllegalArgumentException.class, () -> new Connection(null, null, 1.5));
    }

    @Test
    void restaureLesPoidsEtLEtatEnCasDEchecDEntrainement() {
        Activation instable = new Activation() {
            @Override
            public double apply(double x) {
                return x;
            }

            @Override
            public double derivative(double x) {
                return x > 1 ? Double.NaN : 1.0;
            }
        };
        Neuron entree = new Neuron(new Identity());
        Neuron sortie = new Neuron(instable);
        sortie.connectFrom(entree, 0.5);
        NeuralNetwork network = new NeuralNetwork(List.of(
                new Layer(LayerType.INPUT, List.of(entree)),
                new Layer(LayerType.OUTPUT, List.of(sortie))));
        List<NetworkState> visites = new ArrayList<>();
        network.observe((previous, current) -> visites.add(current));

        enTantQue("trainer", "train123", () -> {
            network.fit();
            visites.clear();
            assertThrows(ArithmeticException.class,
                    () -> network.train(new double[][]{{1}, {4}}, new double[][]{{1}, {0}}, 1, 0.5));
        });

        assertEquals(0.5, sortie.incoming().get(0).weight(), 0.0);
        assertEquals(List.of(NetworkState.TRAINING, NetworkState.READY), visites);
        assertEquals(NetworkState.READY, network.state());

        // Le reseau reste utilisable apres l'echec
        entrainer(network);
        assertEquals(NetworkState.TRAINED, network.state());
        assertArrayEquals(new double[]{0.75}, predire(network, INPUTS[0]), 1e-9);
    }

    @Test
    void adapteLAncienneInterfaceDActivation() {
        Activation adapter = new ActivationAdapter(new LegacyTanh());
        assertEquals(Math.tanh(0.5), adapter.apply(0.5), 1e-12);
        assertEquals(1 - Math.pow(Math.tanh(0.5), 2), adapter.derivative(0.5), 1e-12);
        assertEquals(0.5, new Sigmoid().apply(0), 1e-12);
        assertEquals(0.25, new Sigmoid().derivative(0), 1e-12);
        assertEquals(-2, new Identity().apply(-2), 0);
    }

    @Test
    void softmaxProduitDesProbabilitesStables() {
        Softmax softmax = new Softmax();
        double[] p = softmax.apply(new double[]{1001, 1000});
        assertEquals(0.7310585786, p[0], 1e-6);
        assertEquals(0.2689414214, p[1], 1e-6);
        assertEquals(1.0, p[0] + p[1], 1e-12);
        double[] uniforme = softmax.apply(new double[]{3, 3, 3});
        assertArrayEquals(new double[]{1.0 / 3, 1.0 / 3, 1.0 / 3}, uniforme, 1e-12);
        assertThrows(IllegalArgumentException.class, () -> softmax.apply(new double[0]));
        assertThrows(IllegalArgumentException.class, () -> softmax.apply(new double[]{Double.NaN}));
    }

    @Test
    void securiteExigeAuthentificationEtRoles() {
        NeuralNetwork network = linearNetwork();

        // Anonyme : tout est refuse
        assertThrows(SecurityException.class, network::fit);
        assertThrows(SecurityException.class, () -> network.train(INPUTS, TARGETS, 1, 0.1));
        assertThrows(SecurityException.class, () -> network.predict(INPUTS[0]));

        // Mauvais identifiants
        assertThrows(SecurityException.class, () -> SecurityContext.authenticate("trainer", "mauvais"));
        assertThrows(SecurityException.class, () -> SecurityContext.authenticate("inconnu", "x"));

        // READER : ne peut ni fit ni train, mais peut predire une fois le reseau entraine
        enTantQue("reader", "read123", () -> {
            assertThrows(SecurityException.class, network::fit);
            assertThrows(SecurityException.class, () -> network.train(INPUTS, TARGETS, 1, 0.1));
        });

        entrainer(network);

        enTantQue("reader", "read123", () -> {
            assertArrayEquals(new double[]{0.75}, network.predict(INPUTS[0]), 1e-9);
        });

        // Apres logout, la session est bien fermee
        assertThrows(SecurityException.class, () -> network.predict(INPUTS[0]));
    }

    @Test
    void journaliseToutesLesMethodesYComprisLesAppelsRefuses() {
        Logger logger = Logger.getLogger(LoggingAspect.class.getName());
        Level ancienNiveau = logger.getLevel();
        boolean anciensParents = logger.getUseParentHandlers();
        List<String> messages = new ArrayList<>();
        Handler handler = new Handler() {
            @Override
            public void publish(LogRecord record) {
                messages.add(record.getMessage());
            }

            @Override
            public void flush() {
            }

            @Override
            public void close() {
            }
        };
        logger.setLevel(Level.FINE);
        logger.setUseParentHandlers(false);
        logger.addHandler(handler);
        try {
            NeuralNetwork network = linearNetwork();
            assertThrows(SecurityException.class, () -> network.predict(INPUTS[0]));
            long entreesPredict = messages.stream()
                    .filter(m -> m.startsWith("Entree") && m.contains("NeuralNetwork.predict"))
                    .count();
            long sortiesPredict = messages.stream()
                    .filter(m -> m.startsWith("Sortie") && m.contains("NeuralNetwork.predict")
                            && m.matches(".*\\(\\d+\\.\\d{3} ms\\).*"))
                    .count();
            assertTrue(entreesPredict >= 1);
            assertEquals(entreesPredict, sortiesPredict);

            messages.clear();
            entrainer(network);
            assertTrue(messages.stream().anyMatch(m -> m.startsWith("Entree") && m.contains("fit")));
            assertTrue(messages.stream().anyMatch(m -> m.startsWith("Entree") && m.contains("train")));
            assertTrue(messages.stream().anyMatch(m -> m.startsWith("Entree") && m.contains("forward")));
            assertTrue(messages.stream().anyMatch(m -> m.startsWith("Entree") && m.contains("backpropagate")));
            assertTrue(messages.stream().anyMatch(m -> m.startsWith("Entree") && m.contains("evaluate")));
            assertTrue(messages.stream().anyMatch(m -> m.startsWith("Entree") && m.contains("update")));
        } finally {
            logger.removeHandler(handler);
            logger.setLevel(ancienNiveau);
            logger.setUseParentHandlers(anciensParents);
        }
    }
}
