package ma.enset.neuralnet.aspect;

import ma.enset.neuralnet.core.NeuralNetwork;
import org.aspectj.lang.ProceedingJoinPoint;
import org.aspectj.lang.annotation.Around;
import org.aspectj.lang.annotation.Aspect;
import org.aspectj.lang.annotation.DeclarePrecedence;
import org.aspectj.lang.reflect.MethodSignature;

import java.lang.reflect.Modifier;
import java.util.Locale;
import java.util.logging.Level;
import java.util.logging.Logger;

/**
 * Aspect de journalisation de toutes les methodes applicatives
 * (packages core et activation) : entree, sortie et duree d'execution.
 *
 * Les methodes publiques du reseau (fit, train, predict) sont journalisees
 * au niveau INFO ; les methodes internes (neurones, connexions, forward,
 * backward, ...) au niveau FINE pour ne pas saturer la console pendant
 * l'entrainement.
 */
@Aspect
@DeclarePrecedence("ma.enset.neuralnet.aspect.LoggingAspect, ma.enset.neuralnet.aspect.SecurityAspect")
public class LoggingAspect {

    private static final Logger LOGGER = Logger.getLogger(LoggingAspect.class.getName());

    @Around("(execution(* ma.enset.neuralnet.core..*(..))"
            + " || execution(* ma.enset.neuralnet.activation..*(..)))"
            + " && !within(ma.enset.neuralnet.core.NeuralNetworkTest)")
    public Object journaliser(ProceedingJoinPoint appel) throws Throwable {
        MethodSignature signature = (MethodSignature) appel.getSignature();
        boolean apiPublique = signature.getDeclaringType() == NeuralNetwork.class
                && Modifier.isPublic(signature.getModifiers());
        Level niveau = apiPublique ? Level.INFO : Level.FINE;
        String methode = signature.toShortString();

        LOGGER.log(niveau, () -> "Entree  " + methode);
        long debut = System.nanoTime();
        try {
            return appel.proceed();
        } finally {
            double dureeMs = (System.nanoTime() - debut) / 1_000_000.0;
            LOGGER.log(niveau, () -> String.format(Locale.ROOT, "Sortie  %s (%.3f ms)", methode, dureeMs));
        }
    }
}
