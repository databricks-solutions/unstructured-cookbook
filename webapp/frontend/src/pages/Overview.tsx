import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { api, type Recipe, type Status } from "../api";
import { Pill, Pipeline, Sparkle, Spinner } from "../components/ui";

export default function Overview() {
  const [recipes, setRecipes] = useState<Recipe[] | null>(null);
  const [status, setStatus] = useState<Status | null>(null);
  const [err, setErr] = useState("");

  useEffect(() => {
    api.recipes().then(setRecipes).catch((e) => setErr(String(e.message ?? e)));
    api.status().then(setStatus).catch(() => {});
  }, []);

  const totals = (recipes ?? []).reduce(
    (a, r) => ({ files: a.files + (r.counts.ga?.files ?? 0), ga: a.ga + (r.counts.ga?.chunks ?? 0), beta: a.beta + (r.counts.beta?.chunks ?? 0) }),
    { files: 0, ga: 0, beta: 0 },
  );
  const eps = status ? Object.values(status.endpoints) : [];
  const idx = status ? Object.values(status.indexes) : [];

  return (
    <main className="page">
      <div className="page-head">
        <div>
          <h1>Turn any file into search-ready chunks</h1>
          <p className="lede">
            Six recipes, each taking a file type from a Unity Catalog volume to chunks you can search, with the same output schema
            every time. Pick a recipe to see its source files, what the parser extracted, and a live search.
          </p>
        </div>
      </div>

      <div className="briefing">
        <div className="briefing-icon"><Sparkle /></div>
        <div>
          <div className="eyebrow blue">How it works</div>
          <p>
            Every recipe runs <b>raw file → parse / transcribe → chunk → embed → index → search</b>. Each recipe page maps
            the Databricks products that can do each step, with the API linked to its docs; Beta features are tagged{" "}
            <span className="tag">Beta</span>. Each recipe has three notebooks, one per search layer: <b>Databricks AI Search</b>{" "}
            (<code>ai_search</code>), <b>vector optimization</b> (<code>nearest_by_beta</code>) and <b>Lakebase Search</b>{" "}
            (<code>lakebase_search</code>). The search box on
            each page uses Databricks AI Search.
          </p>
        </div>
      </div>

      <section className="section">
        <div className="section-head">
          <h2>Recipes</h2>
          <span className="hint">Open a recipe to browse its files and try a search</span>
        </div>
        {err && <div className="error">Could not load recipes: {err}</div>}
        {!recipes && !err && <div className="empty"><Spinner /> Loading…</div>}
        <div className="grid3">
          {recipes?.map((r) => {
            const c = r.counts.ga;
            return (
              <div className="card recipe-card" key={r.id}>
                <div className="card-row">
                  <span className="eyebrow">{r.num} · {r.label}</span>
                  {c ? <Pill tone="green">{c.chunks} chunks</Pill> : <Pill>not built</Pill>}
                </div>
                <h3>{r.title}</h3>
                <div className="muted small">{r.blurb}</div>
                <Pipeline steps={r.stages.slice(1).map((s) => s.name)} />
                <div className="actions">
                  <Link className="btn primary" to={`/recipes/${r.id}`}>Open recipe</Link>
                  <span className="muted small" style={{ alignSelf: "center" }}>{c?.files ?? 0} source file{c?.files === 1 ? "" : "s"}</span>
                </div>
              </div>
            );
          })}
          <div className="card recipe-card">
            <div className="card-row">
              <span className="eyebrow">07 · API</span>
              <Pill tone="amber">live</Pill>
            </div>
            <h3>AI Functions REST API</h3>
            <div className="muted small">
              Upload one document and get it parsed, its fields extracted, classified and decided on in seconds, through
              the same REST calls an app would use.
            </div>
            <Pipeline steps={["Upload", "REST API", "Result"]} />
            <div className="actions"><Link className="btn primary" to="/rest-api">Try it</Link></div>
          </div>
        </div>
      </section>

      <section className="section">
        <div className="section-head">
          <h2>At a glance</h2>
        </div>
        <div className="grid4">
          <div className="tile"><div className="eyebrow muted">Source files</div><div className="big">{totals.files}</div></div>
          <div className="tile"><div className="eyebrow muted">Chunks</div><div className="big">{totals.ga}</div></div>
          <div className="tile">
            <div className="eyebrow muted">Databricks AI Search indexes</div>
            <div className="big">{idx.filter((i) => i.ready).length}<small>/ {idx.length || "-"} ready</small></div>
          </div>
          <div className="tile">
            <div className="eyebrow muted">Model endpoints</div>
            <div className="big">{eps.filter((e) => e === "READY").length}<small>/ {eps.length || "-"} ready</small></div>
          </div>
        </div>
      </section>
    </main>
  );
}
