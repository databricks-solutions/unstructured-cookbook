import type { ReactNode } from "react";
import type { Stage } from "../api";

export function Logo() {
  // Stacked-layers mark in Databricks lava
  return (
    <svg width="30" height="30" viewBox="0 0 32 32" aria-hidden>
      <path d="M16 3 29 10 16 17 3 10Z" fill="#FF3621" />
      <path d="M3 15.5 16 22.5 29 15.5" stroke="#FF3621" strokeWidth="2.6" fill="none" strokeLinejoin="round" />
      <path d="M3 21 16 28 29 21" stroke="#FF3621" strokeWidth="2.6" fill="none" strokeLinejoin="round" />
    </svg>
  );
}

/** Stage map at the top of a recipe: each stage lists the products that can do it; the API under each links to its doc. */
export function StageMap({ stages }: { stages: Stage[] }) {
  const link = (href: string, text: string) => <a className="api" href={href} target="_blank" rel="noreferrer">{text}</a>;
  return (
    <div className="smap-wrap">
      <div className="smap" style={{ gridTemplateColumns: `repeat(${stages.length}, minmax(0, 1fr))` }}>
        {stages.map((st) => (
          <div className="smap-stage" key={st.name}>
            <h3>{st.name}</h3>
            <div className="smap-box">
              {st.boxes.map((bx, i) => (
                <div className="smap-m" key={i}>
                  {bx.product}
                  <small>
                    {link(bx.href, bx.api)}
                    {bx.model && <> · {link(bx.model.href, bx.model.name)}</>}
                    {bx.beta && <span className="tag">Beta</span>}
                  </small>
                </div>
              ))}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}

export function Pipeline({ steps }: { steps: string[] }) {
  return (
    <div className="pipeline">
      {steps.map((s, i) => (
        <span key={s} className="stepwrap">
          {i > 0 && <span className="arrow">→</span>}
          <span className={`step${s.endsWith("(Beta)") ? " beta" : ""}`}>{s}</span>
        </span>
      ))}
    </div>
  );
}

export function Pill({ tone = "gray", children, dot = true }: { tone?: "green" | "amber" | "gray"; children: ReactNode; dot?: boolean }) {
  return <span className={`pill ${tone}${dot ? "" : " nodot"}`}>{children}</span>;
}

// "Notebook example on GitHub" button, the same on every page; disabled-looking span until the link is configured
export function NotebookLink({ url }: { url: string | null | undefined }) {
  return url
    ? <a className="nb-link" href={url} target="_blank" rel="noreferrer">Notebook example on GitHub ↗</a>
    : <span className="nb-link" title="GitHub link not set yet (COOKBOOK_GITHUB_NOTEBOOKS in app.yaml)">Notebook example on GitHub ↗</span>;
}

export function Spinner() { return <span className="spinner" aria-label="loading" />; }

export function Sparkle() {
  return (
    <svg width="18" height="18" viewBox="0 0 24 24" aria-hidden>
      <path d="M12 2l2.2 6.3L20 10l-5.8 1.7L12 18l-2.2-6.3L4 10l5.8-1.7z" fill="#FF3621" />
    </svg>
  );
}
