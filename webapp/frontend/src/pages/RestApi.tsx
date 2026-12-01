import { useEffect, useRef, useState, type ReactNode } from "react";
import { api, fileUrl, fmtSeconds, type ClassifyOut, type DecideOut, type ExtractOut, type ParseOut } from "../api";
import { NotebookLink, Pill, Spinner } from "../components/ui";

// One sample W-2 (synthetic, CC0) from the recipe 01 volume, parsed live from its volume path
const SAMPLE_NAME = "W2_XL_input_clean_2990.pdf";
const W2_FIELDS = "employee_name, employer_name, wages, federal_income_tax_withheld, tax_year";
const LABELS = "W-2 tax form, 1099 contractor form, invoice, research paper, slide deck";
const REF = "https://docs.databricks.com/api/ai-functions/v1/";

// The sample's parse is kept for the browser session, so revisiting the page does not parse it (and pay) again
let samplePromise: Promise<{ parse: ParseOut; image: string | null }> | null = null;
function loadSample() {
  samplePromise ??= api.files("w2").then(async (files) => {
    const f = files.find((x) => x.name === SAMPLE_NAME) ?? files[0];
    if (!f) throw new Error("no sample W-2 found");
    const [parse, page] = await Promise.all([api.parseSample(f.path), api.parsed("w2", f.path, 0).catch(() => null)]);
    return { parse, image: page?.image ?? null };
  }).catch((e) => { samplePromise = null; throw e; });   // allow a retry after an error
  return samplePromise;
}

type Question = { type: string; instructions: string };

const errText = (e: unknown) => String((e as Error).message);
const Time = ({ s, extra }: { s: number; extra?: string }) => <div className="rest-time">{fmtSeconds(s)}{extra ? ` · ${extra}` : ""}</div>;

function Head({ title, api: path, tone, label, h = "h3" }: { title: string; api: string; tone: "green" | "amber"; label: string; h?: "h2" | "h3" }) {
  const T = h;
  return (
    <div className="card-row" style={{ alignItems: "flex-start" }}>
      <div>
        <T style={{ margin: 0 }}>{title}</T>
        <a className="api rest-sub" href={REF + path} target="_blank" rel="noreferrer">POST /api/2.0/ai-functions/{path}</a>
      </div>
      <Pill tone={tone}>{label}</Pill>
    </div>
  );
}

function Drop({ onFile, busy }: { onFile: (f: File) => void; busy: boolean }) {
  const ref = useRef<HTMLInputElement>(null);
  return (
    <div className="drop" onClick={() => !busy && ref.current?.click()}
         onDragOver={(e) => e.preventDefault()}
         onDrop={(e) => { e.preventDefault(); const f = e.dataTransfer.files[0]; if (f && !busy) onFile(f); }}>
      <input ref={ref} type="file" hidden accept=".pdf,.docx,.doc,.pptx,.ppt,.png,.jpg,.jpeg,.tif,.tiff"
             onChange={(e) => { const f = e.target.files?.[0]; e.target.value = ""; if (f) onFile(f); }} />
      {busy ? <><Spinner /> Parsing…</> : <><b>Choose a document</b><div className="muted small">click or drop a file · max 25 MB</div></>}
    </div>
  );
}

export default function RestApi() {
  const [mode, setMode] = useState<"sample" | "own">("sample");
  const [sample, setSample] = useState<ParseOut | null>(null);
  const [own, setOwn] = useState<ParseOut | null>(null);
  const p = mode === "sample" ? sample : own;
  const [nb, setNb] = useState<string | null>(null);
  useEffect(() => { api.notebookUrl("07").then((x) => setNb(x.url)).catch(() => {}); }, []);
  return (
    <main className="page">
      <div className="page-head">
        <div>
          <div className="eyebrow">07 · REST API</div>
          <h1 style={{ marginTop: 4 }}>One file in, structured result out</h1>
          <p className="lede">
            Call AI Functions over REST: parse, extract, classify and decide. Each call is a plain HTTPS request an app or
            script can make with a Databricks token. The document is parsed once, and the other calls reuse that result.
            Timings are measured live.
          </p>
        </div>
        <NotebookLink url={nb} />
      </div>
      <div className="split">
        <ParseCard mode={mode} setMode={setMode} sample={sample} setSample={setSample} own={own} setOwn={setOwn} />
        <AskCard p={p} w2={mode === "sample"} />
      </div>
      <div className="card section">
        <h2>Limits and typical times</h2>
        <table style={{ marginTop: 10 }}>
          <thead><tr><th>Call</th><th>Stage</th><th>Rate limit (per workspace)</th><th>Typical time (1-page W-2)</th></tr></thead>
          <tbody>
            <tr><td>Parse</td><td>GA</td><td>not stated</td><td>~12 s</td></tr>
            <tr><td>Extract</td><td>GA</td><td>120/min</td><td>~10-14 s</td></tr>
            <tr><td>Classify</td><td>GA</td><td>1,200/min</td><td>~1-2 s</td></tr>
            <tr><td>Decide</td><td>Beta</td><td>1,200/min</td><td>~0.3 s</td></tr>
          </tbody>
        </table>
      </div>
    </main>
  );
}

function ParseCard(props: { mode: "sample" | "own"; setMode: (m: "sample" | "own") => void;
                            sample: ParseOut | null; setSample: (p: ParseOut | null) => void;
                            own: ParseOut | null; setOwn: (p: ParseOut | null) => void }) {
  const { mode, setMode, sample, setSample, own, setOwn } = props;
  const [image, setImage] = useState<string | null>(null);
  const [sampleBusy, setSampleBusy] = useState(false);
  const [ownBusy, setOwnBusy] = useState(false);
  const [sampleErr, setSampleErr] = useState("");
  const [ownErr, setOwnErr] = useState("");
  const [ownName, setOwnName] = useState("");
  const upload = useRef(0);   // id of the latest upload; answers to older ones are dropped
  useEffect(() => {
    let live = true;
    setSampleBusy(true);
    loadSample().then((x) => { if (live) { setSample(x.parse); setImage(x.image); } })
                .catch((e) => { if (live) setSampleErr(errText(e)); })
                .finally(() => { if (live) setSampleBusy(false); });
    return () => { live = false; };
  }, []);
  const onUpload = async (f: File) => {
    const id = ++upload.current;
    setOwnName(f.name); setOwnBusy(true); setOwnErr(""); setOwn(null);
    try { const p = await api.parse(f); if (id === upload.current) setOwn(p); }
    catch (e) { if (id === upload.current) setOwnErr(errText(e)); }
    finally { if (id === upload.current) setOwnBusy(false); }
  };
  const busy = mode === "sample" ? sampleBusy : ownBusy;
  const err = mode === "sample" ? sampleErr : ownErr;
  const p = mode === "sample" ? sample : own;

  return (
    <div className="card">
      <Head title="1 · Parse a document" api="ai-parse-document" tone="green" label="GA" h="h2" />
      <div className="toggle light" style={{ margin: "14px 0 0" }}>
        <button className={mode === "sample" ? "on" : ""} onClick={() => setMode("sample")}>Sample W-2</button>
        <button className={mode === "own" ? "on" : ""} onClick={() => setMode("own")}>Upload your own</button>
      </div>
      {mode === "sample" ? (
        <div className="rest-doc">
          {image ? <img src={fileUrl(image)} alt="sample W-2" /> : <div style={{ height: 300 }} />}
          <div className="meta"><span>{SAMPLE_NAME}</span><span className="tag2">synthetic W-2 · CC0</span></div>
        </div>
      ) : (
        <>
          <p className="muted small" style={{ margin: "12px 0 10px" }}>
            PDF, DOCX, PPTX, JPG, PNG or TIFF, up to 100 pages. Sent inline as base64; not saved to a volume or table.
          </p>
          <Drop busy={busy} onFile={onUpload} />
          {own && <div className="small muted" style={{ marginTop: 8 }}>{ownName}</div>}
        </>
      )}
      {busy && mode === "sample" && <div className="muted small" style={{ marginTop: 10 }}><Spinner /> Parsing…</div>}
      {err && <div className="error" style={{ marginTop: 12 }}>{err}</div>}
      {p && (
        <>
          <Time s={p.seconds} extra={`${p.pages} page(s), ${p.elements.length} elements${p.errors ? ", with page errors" : ""}`} />
          <div style={{ maxHeight: 260, overflow: "auto" }}>
            <table>
              <thead><tr><th>#</th><th>Type</th><th>Content</th></tr></thead>
              <tbody>{p.elements.map((e) => <tr key={e.id}><td>{e.id}</td><td className="small">{e.type}</td><td className="textcell small">{e.text}</td></tr>)}</tbody>
            </table>
          </div>
        </>
      )}
    </div>
  );
}

function AskCard({ p, w2 }: { p: ParseOut | null; w2: boolean }) {
  return (
    <div className="card">
      <h2>2 · Ask about it</h2>
      <p className="muted small" style={{ margin: "4px 0 0" }}>Each call takes the parse result from step 1, so the file is parsed only once.</p>
      {!p ? <div className="drop" style={{ cursor: "default", marginTop: 14 }}><span className="muted">Waiting for step 1</span></div> : (
        <>
          <ExtractBlock key={"x" + p.parse_id} pid={p.parse_id} w2={w2} />
          <ClassifyBlock key={"c" + p.parse_id} pid={p.parse_id} />
          <DecideBlock key={"d" + p.parse_id} pid={p.parse_id} />
        </>
      )}
    </div>
  );
}

function Block({ children }: { children: ReactNode }) { return <div className="rest-block">{children}</div>; }

function ExtractBlock({ pid, w2 }: { pid: string; w2: boolean }) {
  const [fields, setFields] = useState(w2 ? W2_FIELDS : "");   // pre-filled for the sample W-2; empty for your own file
  const [x, setX] = useState<ExtractOut | null>(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");
  const go = async () => {
    setBusy(true); setErr("");
    try { setX(await api.extract(pid, fields.split(","))); } catch (e) { setErr(errText(e)); } finally { setBusy(false); }
  };
  return (
    <Block>
      <Head title="Extract fields" api="ai-extract" tone="green" label="GA" />
      <div className="searchbox" style={{ marginTop: 10 }}>
        <input className="input" value={fields} placeholder="e.g. invoice_number, vendor, total, due_date" onChange={(e) => setFields(e.target.value)} />
        <button className="btn primary" onClick={go} disabled={busy || !fields.trim()}>{busy ? <Spinner /> : "Extract"}</button>
      </div>
      <div className="muted small" style={{ marginTop: 6 }}>
        {w2 ? "Comma-separated field names, pre-filled for a W-2. Edit freely." : "Comma-separated field names: type the fields you want from your file."}
      </div>
      {err && <div className="error" style={{ marginTop: 8 }}>{err}</div>}
      {x && (
        <>
          <Time s={x.seconds} />
          <div className="rest-kv">
            {Object.entries(x.response ?? {}).map(([k, v]) => {
              const o = v as { value?: unknown; confidence_score?: number };
              return [<div key={k + "k"} className="muted">{k}</div>, <div key={k + "v"}><b>{String(o?.value ?? "-")}</b></div>,
                <div key={k + "c"} className="c">{o?.confidence_score !== undefined ? `conf ${o.confidence_score}` : ""}</div>];
            })}
          </div>
        </>
      )}
    </Block>
  );
}

function ClassifyBlock({ pid }: { pid: string }) {
  const [labels, setLabels] = useState(LABELS);
  const [c, setC] = useState<ClassifyOut | null>(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");
  const go = async () => {
    setBusy(true); setErr("");
    try { setC(await api.classify(pid, labels.split(","))); } catch (e) { setErr(errText(e)); } finally { setBusy(false); }
  };
  const top = Array.isArray(c?.response) ? c!.response : c?.response ? [c.response] : [];
  return (
    <Block>
      <Head title="Classify" api="ai-classify" tone="green" label="GA" />
      <div className="searchbox" style={{ marginTop: 10 }}>
        <input className="input" value={labels} onChange={(e) => setLabels(e.target.value)} />
        <button className="btn primary" onClick={go} disabled={busy}>{busy ? <Spinner /> : "Classify"}</button>
      </div>
      <div className="muted small" style={{ marginTop: 6 }}>Comma-separated labels (at least 2). Edit freely.</div>
      {err && <div className="error" style={{ marginTop: 8 }}>{err}</div>}
      {c && (
        <>
          <Time s={c.seconds} />
          <div className="rest-kv">
            {top.map((o, i) => [<div key={i + "k"} className="muted">label</div>, <div key={i + "v"}><b>{String(o.value ?? "-")}</b></div>,
              <div key={i + "c"} className="c">{o.confidence_score !== undefined ? `conf ${o.confidence_score}` : ""}</div>])}
          </div>
        </>
      )}
    </Block>
  );
}

function DecideBlock({ pid }: { pid: string }) {
  const [questions, setQuestions] = useState<Record<string, Question>>({});
  useEffect(() => { api.decideQuestions().then(setQuestions).catch(() => {}); }, []);
  const [d, setD] = useState<DecideOut | null>(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");
  const go = async () => {
    setBusy(true); setErr("");
    try { setD(await api.decide(pid)); } catch (e) { setErr(errText(e)); } finally { setBusy(false); }
  };
  const show = (id: string) => {
    const a = d?.answers?.[id];
    if (!a) return "";
    if (a.type === "noul") return `${Math.round((a.probability ?? 0) * 100)}% yes`;
    if (a.type === "choice") return a.choice ?? "";
    const top = Object.keys(a.legend ?? {}).length - 1;
    return `${a.score} of 0-${top}: ${a.legend?.[String(Math.round(a.score ?? 0))] ?? ""}`;
  };
  return (
    <Block>
      <Head title="Decide" api="ai-decide" tone="amber" label="Beta" />
      <div className="muted small" style={{ marginTop: 8 }}>Three questions in one call: a yes/no probability, a choice and a score.</div>
      <div className="rest-kv">
        {Object.entries(questions).map(([id, q]) => [
          <div key={id + "q"} className="small">{q.instructions}</div>,
          <div key={id + "a"}><b>{show(id)}</b></div>,
          <div key={id + "t"} className="c">{q.type}</div>])}
      </div>
      <div style={{ marginTop: 10, display: "flex", gap: 12, alignItems: "center" }}>
        <button className="btn primary" onClick={go} disabled={busy}>{busy ? <Spinner /> : "Decide"}</button>
        {d && <span className="rest-time" style={{ margin: 0 }}>{fmtSeconds(d.seconds)}</span>}
      </div>
      {err && <div className="error" style={{ marginTop: 8 }}>{err}</div>}
    </Block>
  );
}
