import { useAuth } from "@clerk/react";
import App from "./App";
import AuthPage from "./AuthPage";

/** Keep all private workspace state inside the authenticated user's lifetime. */
export default function SessionGate() {
  const { isLoaded, isSignedIn, userId } = useAuth();
  if (!isLoaded) return <main className="session-loading" role="status" aria-label="Loading OpenPaper" />;
  if (!isSignedIn) return <AuthPage />;
  return <App key={userId} />;
}
