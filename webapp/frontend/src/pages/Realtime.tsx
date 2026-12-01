import { useRef, useState } from "react";
import { api, fmtSeconds, type ExtractOut, type ParseOut, type TranscribeOut } from "../api";
import type { Track } from "../api";
import { Pill, Spinner } from "../components/ui";

function Drop({ accept, label, onFile, busy }: { accept: string; label: string; onFile: (f: File) => void; busy: boolean }) {
  const ref = useRef<HTMLInputElement>(null);
  return (
    <div className="drop" onClick={() => !busy && ref.current?.click()}
         onDragOver={(e) => e.preventDefault()}
         onDrop={(e) => { e.preventDefault(); const f = e.dataTransfer.files[0]; if (f && !busy) onFile(f); }}>
      <input ref={ref} type="file" accept={accept} hidden onChange={(e) => e.target.files?.[0] && onFile(e.target.files[0])} />
      {busy ? <><Spinner /> Working…</> : <><b>{label}</b><div className="muted small">click or drop a file · max 25 MB</div></>}
    </div>
  );
}

const Timing = ({ api: a, s }: { api: string; s: number }) => <div className="score" style={{ margin: "10px 0" }}>{a} · {fmtSeconds(s)}</div>;

export default function Realtime() {
  return (
    <main className="page">
      <div className="page-head">
        <div>
          <div className="eyebrow">07 · Real-time API</div>
          <h1 style={{ marginTop: 4 }}>One file in, structured result out</h1>
          <p className="lede">
            The request/response version of the recipes. Each call below is a plain HTTPS request an app or script can
            make with a Databricks token. Timings are measured live.
          </p>
        </div>
      </div>
      <div className="split">
        <ParseCard />
        <TranscribeCard />
      </div>
      <div className="card section">
        <h2>Which API for which job</h2>
        <table style={{ marginTop: 10 }}>
          <thead><tr><th>Job</th><th>API</th><th>Stage</th><th>Measured</th></tr></thead>
          <tbody>
            <tr><td>Parse one document</td><td><code>POST /api/2.0/ai-functions/ai-parse-document</code></td><td>GA</td><td>1 page ~12 s, 15 pages ~48 s, 28 slides ~101 s</td></tr>
            <tr><td>Extract fields / classify</td><td><code>POST /api/2.0/ai-functions/ai-extract</code>, <code>ai-classify</code></td><td>GA</td><td>~8–11 s / ~1.5 s</td></tr>
            <tr><td>Search an index</td><td><code>POST /api/2.0/vector-search/indexes/…/query</code></td><td>GA</td><td>0.2–0.6 s</td></tr>
            <tr><td>Transcribe speech</td><td><code>ai_transcribe</code> through <code>POST /api/2.0/sql/statements</code></td><td>Beta</td><td>~8.5 s for 44 s of audio</td></tr>
            <tr><td>Bulk parse a folder</td><td><code>POST /api/2.0/ai-functions/batches</code> (async, poll)</td><td>Beta</td><td>10 PDFs in ~42 s</td></tr>
          </tbody>
        </table>
      </div>
    </main>
  );
}

function ParseCard() {
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");
  const [p, setP] = useState<ParseOut | null>(null);
  const [fields, setFields] = useState("employee_name, employer_name, wages, federal_income_tax_withheld, tax_year");
  const [x, setX] = useState<ExtractOut | null>(null);
  const [xBusy, setXBusy] = useState(false);

  const parse = async (f: File) => {
    setBusy(true); setErr(""); setP(null); setX(null);
    try { setP(await api.parse(f)); } catch (e) { setErr(String((e as Error).message)); } finally { setBusy(false); }
  };
  const extract = async () => {
    if (!p) return;
    setXBusy(true); setErr("");
    try { setX(await api.extract(p.parse_id, fields.split(","))); } catch (e) { setErr(String((e as Error).message)); } finally { setXBusy(false); }
  };

  return (
    <div className="card">
      <div className="card-row"><h2>Parse a document</h2><Pill tone="green">GA</Pill></div>
      <p className="muted small">PDF, DOCX, PPTX, JPG, PNG or TIFF, up to 100 pages. Sent inline as base64, nothing stored.</p>
      <Drop accept=".pdf,.docx,.doc,.pptx,.ppt,.png,.jpg,.jpeg,.tif,.tiff" label="Choose a document" onFile={parse} busy={busy} />
      {err && <div className="error" style={{ marginTop: 12 }}>{err}</div>}
      {p && (
        <>
          <Timing api={p.api} s={p.seconds} />
          <div className="small muted">{p.pages} page(s), {p.elements.length} elements{p.errors ? " · with page errors" : ""}</div>
          <div style={{ maxHeight: 260, overflow: "auto", marginTop: 8 }}>
            <table>
              <thead><tr><th>#</th><th>Type</th><th>Content</th></tr></thead>
              <tbody>{p.elements.map((e) => <tr key={e.id}><td>{e.id}</td><td className="small">{e.type}</td><td className="textcell small">{e.text}</td></tr>)}</tbody>
            </table>
          </div>
          <h3 style={{ marginTop: 20 }}>Extract fields</h3>
          <div className="searchbox" style={{ marginTop: 8 }}>
            <input className="input" value={fields} onChange={(e) => setFields(e.target.value)} />
            <button className="btn primary" onClick={extract} disabled={xBusy}>{xBusy ? <Spinner /> : "Extract"}</button>
          </div>
          <div className="muted small" style={{ marginTop: 6 }}>Comma-separated field names; the parse result above is passed to ai-extract.</div>
          {x && (
            <>
              <Timing api={x.api} s={x.seconds} />
              <div className="kv">
                {Object.entries(x.response ?? {}).map(([k, v]) => {
                  const o = v as { value?: unknown; confidence_score?: number };
                  return [<div key={k + "k"} className="muted">{k}</div>, <div key={k + "v"}><b>{String(o?.value ?? v ?? "–")}</b></div>,
                    <div key={k + "c"} className="score">{o?.confidence_score !== undefined ? `conf ${o.confidence_score}` : ""}</div>];
                })}
              </div>
            </>
          )}
        </>
      )}
    </div>
  );
}

function TranscribeCard() {
  const [track, setTrack] = useState<Track>("beta");
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");
  const [t, setT] = useState<TranscribeOut | null>(null);
  const go = async (f: File) => {
    setBusy(true); setErr(""); setT(null);
    try { setT(await api.transcribe(f, track)); } catch (e) { setErr(String((e as Error).message)); } finally { setBusy(false); }
  };
  return (
    <div className="card">
      <div className="card-row">
        <h2>Transcribe audio</h2>
        <div className="mini">
          {(["ga", "beta"] as Track[]).map((t) => (
            <button key={t} className={track === t ? "on" : ""} onClick={() => setTrack(t)}>{t === "ga" ? "Whisper" : "ai_transcribe (Beta)"}</button>
          ))}
        </div>
      </div>
      <p className="muted small">
        {track === "beta"
          ? "MP3, WAV, FLAC, Opus or M4A, English or Spanish. Uploaded to a volume, then one SQL statement returns timestamped, speaker-labelled segments."
          : "Sent to our whisper_large_v3 GPU endpoint (about 5 s for a 34 s clip, plus a cold start when idle). Text only, no timestamps or speakers; ai_transcribe (Beta) adds both."}
      </p>
      <Drop accept=".wav,.mp3,.flac,.opus,.m4a,.ogg" label="Choose an audio file" onFile={go} busy={busy} />
      {err && <div className="error" style={{ marginTop: 12 }}>{err}</div>}
      {t && (
        <>
          <Timing api={t.api} s={t.seconds} />
          {t.duration_s && <div className="small muted">{t.duration_s.toFixed(1)} s of audio, {t.segments.length} segments</div>}
          <div style={{ maxHeight: 360, overflow: "auto", marginTop: 8 }}>
            {t.segments.map((s, i) => (
              <div key={i} style={{ padding: "8px 0", borderBottom: "1px solid var(--oat-2)" }}>
                {s.start !== null && <span className="score">{s.start?.toFixed(1)}–{s.end?.toFixed(1)} s{s.speaker ? ` · speaker ${s.speaker}` : ""}</span>}
                <div>{s.text}</div>
              </div>
            ))}
          </div>
        </>
      )}
    </div>
  );
}
