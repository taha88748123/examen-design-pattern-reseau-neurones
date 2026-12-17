package ma.enset.neuralnet.aspect;

import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.HexFormat;
import java.util.Map;
import java.util.Set;

/**
 * Contexte de securite de l'application : authentification username / mot de
 * passe et roles de l'utilisateur courant.
 *
 * Comptes de demonstration :
 *   trainer / train123  -> TRAINER, READER
 *   reader  / read123   -> READER
 */
public final class SecurityContext {

    private record Compte(String empreinte, Set<String> roles) {
    }

    private static final Map<String, Compte> COMPTES = Map.of(
            "trainer", new Compte(hacher("train123"), Set.of("TRAINER", "READER")),
            "reader", new Compte(hacher("read123"), Set.of("READER")));

    private static final ThreadLocal<Set<String>> ROLES_COURANTES = new ThreadLocal<>();

    private SecurityContext() {
    }

    public static void authenticate(String username, char[] password) {
        Compte compte = COMPTES.get(username);
        if (compte == null || password == null
                || !MessageDigest.isEqual(compte.empreinte().getBytes(StandardCharsets.UTF_8),
                hacher(new String(password)).getBytes(StandardCharsets.UTF_8))) {
            throw new SecurityException("Identifiants invalides");
        }
        ROLES_COURANTES.set(compte.roles());
    }

    public static void authenticate(String username, String password) {
        authenticate(username, password == null ? null : password.toCharArray());
    }

    /** Execute une action dans le contexte d'un compte puis ferme la session. */
    public static void runAs(String username, String password, Runnable action) {
        authenticate(username, password);
        try {
            action.run();
        } finally {
            logout();
        }
    }

    public static void logout() {
        ROLES_COURANTES.remove();
    }

    public static boolean possedeUnRole(String[] rolesAutorises) {
        Set<String> roles = ROLES_COURANTES.get();
        if (roles == null || rolesAutorises == null) {
            return false;
        }
        for (String role : rolesAutorises) {
            if (roles.contains(role)) {
                return true;
            }
        }
        return false;
    }

    static void requireAnyRole(String[] rolesAutorises) {
        if (!possedeUnRole(rolesAutorises)) {
            throw new SecurityException("Acces refuse : role requis " + String.join("/", rolesAutorises));
        }
    }

    private static String hacher(String texte) {
        try {
            byte[] digest = MessageDigest.getInstance("SHA-256")
                    .digest(texte.getBytes(StandardCharsets.UTF_8));
            return HexFormat.of().formatHex(digest);
        } catch (NoSuchAlgorithmException e) {
            throw new IllegalStateException(e);
        }
    }
}
