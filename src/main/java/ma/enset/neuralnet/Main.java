package ma.enset.neuralnet;

import ma.enset.neuralnet.activation.Activation;
import ma.enset.neuralnet.activation.ActivationAdapter;
import ma.enset.neuralnet.activation.Identity;
import ma.enset.neuralnet.activation.LegacyTanh;
import ma.enset.neuralnet.activation.Sigmoid;
import ma.enset.neuralnet.activation.Softmax;
import ma.enset.neuralnet.aspect.SecurityContext;
import ma.enset.neuralnet.core.Dashboard;
import ma.enset.neuralnet.core.DenseNetworkBuilder;
import ma.enset.neuralnet.core.NeuralNetwork;

import java.util.Arrays;
import java.util.Locale;

/**
 * Demonstration du reseau de neurones : State, Observer, Strategy, Adapter,
 * Builder, puis aspects de journalisation et de securite.
 */
public final class Main {

    private Main() {
    }

    public static void main(String[] args) {
        NeuralNetwork network = new DenseNetworkBuilder(3, 42)
                .hidden(new Sigmoid(), new Sigmoid(), new Identity(), new Identity(), new Identity())
                .build(2, new Identity());

        Dashboard dashboard = new Dashboard();
        network.observe(dashboard);
        network.observe((previous, current) ->
                System.out.printf("Etat : %s -> %s%n", previous, current));

        double[][] inputs = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
        double[][] targets = {{0, 0}, {0.4, 0.1}, {0.2, 0.6}, {0.1, 0.3}};

        System.out.println("Reseau dense 3 -> 5 -> 2 (graine 42)");
        System.out.println("Etat initial : " + network.state());
        try {
            network.fit();
        } catch (SecurityException refus) {
            System.out.println("Appel anonyme refuse (" + refus.getMessage() + ")");
        }

        SecurityContext.runAs("trainer", "train123", () -> {
            network.fit();
            System.out.println("Apres fit() : " + network.state());
        });

        try {
            network.train(inputs, targets, 10, 0.1);
        } catch (SecurityException refus) {
            System.out.println("Apres logout, train() refuse (" + refus.getMessage() + ")");
        }

        SecurityContext.runAs("trainer", "train123", () -> {
            network.train(inputs, targets, 8_000, 0.15);
            System.out.println("Apres train() : " + network.state());
        });

        SecurityContext.runAs("reader", "read123", () -> {
            System.out.println("Predictions apres entrainement :");
            for (int i = 0; i < inputs.length; i++) {
                double[] resultat = network.predict(inputs[i]);
                System.out.printf(Locale.ROOT, "  %s -> [%.4f, %.4f] (cible %s)%n",
                        Arrays.toString(inputs[i]), resultat[0], resultat[1], Arrays.toString(targets[i]));
            }
        });

        dashboard.afficher();

        // Adapter : ancienne fonction d'activation LegacyTanh -> contrat Activation
        Activation tanh = new ActivationAdapter(new LegacyTanh());
        System.out.printf(Locale.ROOT, "LegacyTanh via adaptateur : tanh(0.5) = %.4f, derivee = %.4f%n",
                tanh.apply(0.5), tanh.derivative(0.5));

        // Softmax (couche de sortie) : scores -> probabilites
        double[] probabilites = new Softmax().apply(new double[]{2.0, 1.0, 0.1});
        System.out.printf(Locale.ROOT, "Softmax([2.0, 1.0, 0.1]) = [%.4f, %.4f, %.4f]%n",
                probabilites[0], probabilites[1], probabilites[2]);
    }
}
