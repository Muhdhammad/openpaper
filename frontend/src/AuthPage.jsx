import AuthSignInForm from "./AuthSignInForm";
import pane from "./assets/pane.png";
import "./AuthPage.css";

const appearance = {
  options: {
    elevation: "flush",
    logoPlacement: "none",
    socialButtonsPlacement: "top",
    socialButtonsVariant: "blockButton",
  },
  variables: {
    colorPrimary: "#ffffff",
    colorPrimaryForeground: "#000000",
    colorBackground: "#000000",
    colorForeground: "#f5f5f5",
    colorMutedForeground: "#a1a1a1",
    colorMuted: "#141414",
    colorInput: "#000000",
    colorInputForeground: "#f5f5f5",
    colorNeutral: "#ffffff",
    colorBorder: "#292929",
    colorRing: "#d4d4d4",
    fontFamily: '"Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif',
    fontSize: "15px",
    borderRadius: "8px",
  },
  elements: {
    rootBox: "auth-clerk-root",
    cardBox: "auth-clerk-card-box",
    card: "auth-clerk-card",
    header: "auth-clerk-header",
    headerTitle: "auth-clerk-title",
    headerSubtitle: "auth-clerk-subtitle",
    main: "auth-clerk-main",
    socialButtons: "auth-clerk-socials",
    socialButtonsBlockButton: "auth-clerk-social-button",
    socialButtonsBlockButtonText: "auth-clerk-social-label",
    socialButtonsProviderIcon: "auth-clerk-provider-icon",
    dividerRow: "auth-clerk-divider",
    dividerLine: "auth-clerk-divider-line",
    dividerText: "auth-clerk-divider-text",
    formFieldLabel: "auth-clerk-label",
    formFieldInput: "auth-clerk-input",
    formButtonPrimary: "auth-clerk-submit",
    formFieldAction: "auth-clerk-link",
    footer: "auth-clerk-footer",
    footerAction: "auth-clerk-footer-action",
    footerActionText: "auth-clerk-footer-text",
    footerActionLink: "auth-clerk-link",
  },
};

export default function AuthPage() {
  return (
    <main className="auth-page">
      <section className="auth-form-pane" aria-label="Sign in to OpenPaper">
        <div className="auth-form-position">
          <AuthSignInForm appearance={appearance} />
        </div>
      </section>
      <aside className="auth-art-pane" aria-label="Connect the dots">
        <img className="auth-art-image" src={pane} alt="" fetchPriority="high" />
        <div className="auth-art-copy">
          <div className="auth-art-indicators" role="group" aria-label="Image navigation">
            {/* Reserve the remaining positions until more artwork is added. */}
            {[1, 2, 3, 4, 5].map(image => (
              <button
                key={image}
                className="auth-art-indicator"
                type="button"
                aria-label={image === 1 ? "Image 1, current image" : `Image ${image}, coming soon`}
                aria-current={image === 1 ? "true" : undefined}
                title={image === 1 ? "Current image" : "More images coming soon"}
                disabled
              />
            ))}
          </div>
          <p className="auth-art-caption">
            <span>Connect the dots.</span>
            <span>From abstract to evidence.</span>
          </p>
        </div>
      </aside>
    </main>
  );
}
