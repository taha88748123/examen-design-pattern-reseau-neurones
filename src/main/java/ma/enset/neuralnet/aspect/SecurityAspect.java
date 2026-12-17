package ma.enset.neuralnet.aspect;

import org.aspectj.lang.annotation.Aspect;
import org.aspectj.lang.annotation.Before;

/**
 * Aspect de securite : verifie le role requis avant l'execution des methodes
 * du reseau annotees @SecuredBy.
 */
@Aspect
public class SecurityAspect {

    @Before(value = "execution(* ma.enset.neuralnet.core.NeuralNetwork.*(..)) && @annotation(secured)",
            argNames = "secured")
    public void verifier(SecuredBy secured) {
        SecurityContext.requireAnyRole(secured.roles());
    }
}
