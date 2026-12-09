import { useEffect, useId, useLayoutEffect, useRef, useState } from "react";
import { gsap } from "gsap";

const initialHeading = "What do you want to know?";
const workHeading = "What should we work on?";
const greetings = ["Morning, how are things?", "Afternoon, how are things?", "Evening, how are things?", "Moonlight, how are things?"];
const headings = [initialHeading, workHeading, ...greetings];
const headingInterval = 6000;

function localGreeting() {
  const hour = new Date().getHours();
  if (hour < 5 || hour >= 22) return greetings[3];
  if (hour < 12) return greetings[0];
  if (hour < 17) return greetings[1];
  return greetings[2];
}

export default function LandingHeading() {
  const filterId = useId();
  const headingRef = useRef(null);
  const [current, setCurrent] = useState(initialHeading);
  const [incoming, setIncoming] = useState(null);

  useEffect(() => {
    const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
    let index = 0;
    const interval = setInterval(() => {
      if (reducedMotion.matches || document.hidden) return;
      index = (index + 1) % 3;
      const next = index === 0 ? initialHeading : index === 1 ? workHeading : localGreeting();
      setIncoming(next);
    }, headingInterval);
    function stopMotion(event) {
      if (event.matches) setIncoming(null);
    }
    reducedMotion.addEventListener("change", stopMotion);
    return () => {
      clearInterval(interval);
      reducedMotion.removeEventListener("change", stopMotion);
    };
  }, []);

  useLayoutEffect(() => {
    if (!incoming) return;
    const animation = gsap.context(() => {
      gsap.timeline({
        onComplete: () => {
          setCurrent(incoming);
          setIncoming(null);
        },
      })
        .set(".landing-heading-next", { yPercent: 10 })
        .set(".landing-heading-next .landing-heading-text", { opacity: 0 })
        .to(".landing-heading-current .landing-heading-text", { opacity: 0, duration: 0.28, ease: "sine.in" }, 0)
        .to(".landing-heading-current .landing-heading-goo", { opacity: 0.95, duration: 0.19, ease: "sine.out" }, 0.05)
        .to(".landing-heading-current", { yPercent: -9, opacity: 0, duration: 0.46, ease: "power2.inOut" }, 0.12)
        .to(".landing-heading-next", { yPercent: 0, opacity: 1, duration: 0.49, ease: "power3.out" }, 0.18)
        .to(".landing-heading-next .landing-heading-goo", {
          keyframes: [
            { opacity: 1, duration: 0.18, ease: "sine.out" },
            { opacity: 0, duration: 0.31, ease: "sine.inOut" },
          ],
        }, 0.18)
        .to(".landing-heading-next .landing-heading-text", { opacity: 1, duration: 0.38, ease: "sine.inOut" }, 0.29);
    }, headingRef);
    return () => animation.revert();
  }, [incoming]);

  return (
    <h1 className="landing-heading" ref={headingRef} aria-label={current} data-morphing={Boolean(incoming)}
      style={{ "--heading-goo": `url("#${filterId}")` }}>
      <span className="landing-heading-measure" aria-hidden="true">
        {headings.map((heading) => <span key={heading}>{heading}</span>)}
      </span>
      <span className="landing-heading-layers" aria-hidden="true">
        <span className="landing-heading-current">
          <span className="landing-heading-text">{current}</span>
          {incoming && <span className="landing-heading-goo">{current}</span>}
        </span>
        {incoming && <span className="landing-heading-next">
          <span className="landing-heading-text">{incoming}</span>
          <span className="landing-heading-goo">{incoming}</span>
        </span>}
      </span>
      <svg className="landing-heading-filter" width="0" height="0" aria-hidden="true">
        <defs>
          <filter id={filterId} x="-4%" y="-22%" width="108%" height="144%" colorInterpolationFilters="sRGB">
            <feGaussianBlur stdDeviation="1.5" />
            <feColorMatrix type="matrix" values="1 0 0 0 0  0 1 0 0 0  0 0 1 0 0  0 0 0 8 -2" />
          </filter>
        </defs>
      </svg>
    </h1>
  );
}
