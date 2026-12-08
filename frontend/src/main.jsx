import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import './index.css'
import SessionGate from './SessionGate.jsx'
import { ClerkProvider } from '@clerk/react'

const publishableKey = import.meta.env.VITE_CLERK_PUBLISHABLE_KEY
const authLocalization = {
  dividerText: 'Or sign with',
  socialButtonsBlockButtonManyInView: 'Continue with {{provider|titleize}}',
  signIn: {
    start: {
      title: 'Welcome back to OpenPaper',
      titleCombined: 'Welcome back to OpenPaper',
      subtitle: 'Please enter your details to sign in to your account.',
      subtitleCombined: 'Please enter your details to sign in to your account.',
    },
  },
  signUp: {
    start: {
      title: 'Create your OpenPaper account',
      titleCombined: 'Create your OpenPaper account',
      subtitle: 'A place for your papers, questions, and ideas.',
      subtitleCombined: 'A place for your papers, questions, and ideas.',
    },
  },
}

createRoot(document.getElementById('root')).render(
  <StrictMode>
    {publishableKey ? (
      <ClerkProvider publishableKey={publishableKey} afterSignOutUrl="/" localization={authLocalization}>
        <SessionGate />
      </ClerkProvider>
    ) : <div className="utility-content"><h1>Sign-in setup pending</h1><p>This workspace will be available once authentication is configured.</p></div>}
  </StrictMode>,
)
