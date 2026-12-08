import { useState, useSyncExternalStore } from "react";
import { HandleSSOCallback, SignIn, SignUp, useClerk, useSignIn } from "@clerk/react";
import googleIcon from "./assets/auth-google.svg";
import Icon from "./Icons";

function subscribeToHash(callback) {
  window.addEventListener("hashchange", callback);
  return () => window.removeEventListener("hashchange", callback);
}

function authHash() {
  return window.location.hash;
}

function errorMessage(error) {
  const detail = error?.errors?.[0];
  return detail?.longMessage || detail?.message || "Unable to sign in. Please try again.";
}

/** Custom entry form; Clerk continues to own sessions, OAuth and verification. */
export default function AuthSignInForm({ appearance }) {
  const { signIn, fetchStatus } = useSignIn();
  const clerk = useClerk();
  const hash = useSyncExternalStore(subscribeToHash, authHash);
  const [mode, setMode] = useState("login");
  const [pending, setPending] = useState("");
  const [error, setError] = useState("");
  const [email, setEmail] = useState("");
  const [showPassword, setShowPassword] = useState(false);
  const busy = Boolean(pending) || fetchStatus === "fetching";

  function continueWithClerk(nextMode) {
    const verificationRoutes = {
      needs_first_factor: "factor-one",
      needs_second_factor: "factor-two",
      needs_client_trust: "client-trust",
    };
    const step = nextMode === "verification"
      ? (signIn.protectCheck ? "protect-check" : verificationRoutes[signIn.status])
      : "";
    setMode(nextMode);
    window.history.replaceState(null, "", window.location.pathname + window.location.search + (step ? `#/${step}` : ""));
  }

  async function enterWorkspace({ session, decorateUrl }) {
    if (session?.currentTask) {
      await clerk.redirectToTasks({ redirectUrl: "/" });
      return;
    }
    window.location.replace(decorateUrl("/"));
  }

  async function signInWithPassword(event) {
    event.preventDefault();
    if (busy) return;
    const form = event.currentTarget;
    const password = form.elements.password.value;
    setPending("password");
    setError("");
    try {
      const result = await signIn.password({ emailAddress: email.trim(), password });
      if (signIn.protectCheck) {
        form.elements.password.value = "";
        continueWithClerk("verification");
        return;
      }
      if (result.error) {
        setError(errorMessage(result.error));
        return;
      }
      form.elements.password.value = "";
      if (signIn.status === "complete") {
        const finalized = await signIn.finalize({ navigate: enterWorkspace });
        if (finalized.error) setError(errorMessage(finalized.error));
      } else {
        continueWithClerk("verification");
      }
    } catch (failure) {
      setError(errorMessage(failure));
    } finally {
      setPending("");
    }
  }

  async function signInWithProvider(strategy) {
    if (busy) return;
    setPending(strategy);
    setError("");
    try {
      const result = await signIn.sso({
        strategy,
        redirectUrl: new URL("/", window.location.origin).href,
        redirectCallbackUrl: new URL("/#/sso-callback", window.location.origin).href,
      });
      if (result.error) setError(errorMessage(result.error));
    } catch (failure) {
      setError(errorMessage(failure));
    } finally {
      setPending("");
    }
  }

  if (mode === "login" && hash.startsWith("#/sso-callback")) {
    return (
      <div className="auth-callback" role="status">
        <p>Completing sign-in…</p>
        <HandleSSOCallback
          navigateToApp={enterWorkspace}
          navigateToSignIn={() => continueWithClerk("verification")}
          navigateToSignUp={() => continueWithClerk("social-completion")}
        />
      </div>
    );
  }

  if (mode !== "login" || (hash && hash !== "#/")) {
    return (
      <div className="auth-managed-flow">
        {mode === "social-completion" ? (
          <SignUp routing="hash" appearance={appearance} fallbackRedirectUrl="/" />
        ) : (
          <SignIn
            routing="hash"
            appearance={appearance}
            initialValues={{ emailAddress: email }}
            withSignUp={false}
            transferable
            fallbackRedirectUrl="/"
          />
        )}
        <a className="auth-back-link" href="/">Back to sign in</a>
      </div>
    );
  }

  return (
    <div className="auth-login">
      <header className="auth-login-header">
        <h1 className="auth-clerk-title">Welcome back to OpenPaper</h1>
        <p className="auth-clerk-subtitle">Please enter your details to sign in to your account.</p>
      </header>
      <div className="auth-login-socials" aria-label="Social sign-in">
        <button className="auth-social-button auth-clerk-social-button" type="button" disabled={busy} onClick={() => signInWithProvider("oauth_google")}>
          <img src={googleIcon} width="16" height="16" alt="" />
          {pending === "oauth_google" ? "Connecting to Google…" : "Continue with Google"}
        </button>
        <button className="auth-social-button auth-clerk-social-button" type="button" disabled={busy} onClick={() => signInWithProvider("oauth_github")}>
          <span className="auth-github-icon" aria-hidden="true" />
          {pending === "oauth_github" ? "Connecting to GitHub…" : "Continue with GitHub"}
        </button>
      </div>
      <p className="auth-login-divider">Or sign with</p>
      <form className="auth-password-form" onSubmit={signInWithPassword} aria-busy={busy} aria-describedby={error ? "auth-signin-error" : undefined}>
        <div className="auth-field">
          <label className="auth-clerk-label" htmlFor="auth-email">Email</label>
          <input className="auth-clerk-input" id="auth-email" name="email" type="email" autoComplete="username" placeholder="johndoe@gmail.com" required value={email} onChange={event => setEmail(event.target.value)} disabled={busy} />
        </div>
        <div className="auth-field">
          <label className="auth-clerk-label" htmlFor="auth-password">Password</label>
          <div className="auth-password-input">
            <input className="auth-clerk-input" id="auth-password" name="password" type={showPassword ? "text" : "password"} autoComplete="current-password" placeholder="Enter your password" required disabled={busy} />
            <button className="auth-password-toggle" type="button" aria-label={showPassword ? "Hide password" : "Show password"} aria-controls="auth-password" aria-pressed={showPassword} disabled={busy} onClick={() => setShowPassword(visible => !visible)}>
              <Icon name={showPassword ? "eyeOff" : "eye"} size={18} />
            </button>
          </div>
        </div>
        {error && <p className="auth-error" id="auth-signin-error" role="alert">{error}</p>}
        <button className="auth-clerk-submit" type="submit" disabled={busy}>
          {pending === "password" ? "Signing in…" : "Sign In"}
        </button>
      </form>
      <button className="auth-recovery-link" type="button" disabled={busy} onClick={() => setMode("recovery")}>
        Forgot password?
      </button>
    </div>
  );
}
