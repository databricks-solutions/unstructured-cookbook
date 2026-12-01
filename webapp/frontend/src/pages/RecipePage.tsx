import { useEffect, useRef, useState } from "react";
import { useParams, useSearchParams } from "react-router-dom";
import {
  api, fileUrl, fmtSeconds, typeColor,
  type FileItem, type Hit, type ParsedPage, type RecipeDetail, type SearchOut, type SoundLabels, type Track, type Transcript,
} from "../api";
import { Spinner, StageMap } from "../components/ui";

type Slide = { slide: string; image: string; title: string | null };
type Sound = { file: string; path: string; truth: string; top3: string; license: string; uploader: string; url: string };
type Scene = { scene: string; frame: string; at_s: string; image: string; caption: string };

const mmss = (s: number) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
const norm = (p: string) => p.replace("dbfs:", "");

/** Shared selection: which file, which page (documents / slides), and a seek request for audio / video. */
interface Sel {
  path: string; page: number; seek: { t: number; n: number } | null;
  setPath: (p: string) => void; setPage: (n: number) => void; jump: (path: string, opts?: { page?: number; t?: number }) => void;
}

export default function RecipePage() {
  const { id = "w2" } = useParams();
  const track: Track = "ga";   // the page demos with the Databricks AI Search build of each recipe
  const [r, setR] = useState<RecipeDetail | null>(null);
  const [files, setFiles] = useState<FileItem[]>([]);
  const [extras, setExtras] = useState<unknown[]>([]);
  const [err, setErr] = useState("");
  const [path, setPath] = useState("");
  const [page, setPage] = useState(0);
  const [seek, setSeek] = useState<{ t: number; n: number } | null>(null);

  useEffect(() => {
    setR(null); setErr(""); setFiles([]); setExtras([]); setPath(""); setPage(0); setSeek(null);
    api.recipe(id).then(setR).catch((e) => setErr(String(e.message ?? e)));
    api.files(id).then((f) => { setFiles(f); if (f[0]) setPath(f[0].path); }).catch(() => {});
    if (["pptx", "sound", "video"].includes(id)) api.extras(id).then(setExtras).catch(() => {});
  }, [id]);

  const sel: Sel = {
    path, page, seek,
    setPath: (p) => { setPath(norm(p)); setPage(0); },
    setPage,
    jump: (p, o = {}) => {
      setPath(norm(p)); setPage(o.page ?? 0);
      if (o.t !== undefined) setSeek({ t: o.t, n: Date.now() });
      window.scrollTo({ top: 0, behavior: "smooth" });
    },
  };

  return (
    <main className="page">
      {err && <div className="error">{err}</div>}
      {!r && !err && <div className="empty"><Spinner /> Loading…</div>}
      {r && (
        <>
          <div className="page-head">
            <div>
              <div className="eyebrow">{r.num} · {r.label}</div>
              <h1 style={{ marginTop: 4 }}>{r.title}</h1>
              <p className="lede">{r.blurb}</p>
              <div className="srcline">
                Commercial-friendly data:{" "}
                {r.source.links.map(([name, url], i) => (
                  <span key={url}>{i > 0 && " · "}<a href={url} target="_blank" rel="noreferrer">{name}</a></span>
                ))}
                {" "}· {r.source.license}
              </div>
            </div>
            {r.notebook_url
              ? <a className="nb-link" href={r.notebook_url} target="_blank" rel="noreferrer">Notebook example on GitHub ↗</a>
              : <span className="nb-link" title="GitHub link not set yet (COOKBOOK_GITHUB_NOTEBOOKS in app.yaml)">Notebook example on GitHub ↗</span>}
          </div>
          <StageMap stages={r.stages} />
          <div className="recipe-grid">
            <div className="stack">
              <SourceCard r={r} files={files} extras={extras} sel={sel} />
              <SearchCard r={r} track={track} sel={sel} />
            </div>
            <div className="stack">
              <RightCard r={r} track={track} files={files} extras={extras} sel={sel} />
            </div>
          </div>
        </>
      )}
    </main>
  );
}

/* ---------------- source (left, top) ---------------- */
function useSeek(sel: Sel) {
  const media = useRef<HTMLMediaElement | null>(null);
  useEffect(() => {
    if (sel.seek && media.current) { media.current.currentTime = sel.seek.t; media.current.play().catch(() => {}); }
  }, [sel.seek]);
  return media;
}

function SourceCard({ r, files, extras, sel }: { r: RecipeDetail; files: FileItem[]; extras: unknown[]; sel: Sel }) {
  const media = useSeek(sel);
  const fileSelect = (
    <select className="select" value={sel.path} onChange={(e) => sel.setPath(e.target.value)}>
      {files.map((f) => <option key={f.path} value={f.path}>{f.name} · {(f.size / 1e6).toFixed(1)} MB</option>)}
    </select>
  );

  let body = null;
  if (r.preview === "pdf") {
    body = <>{fileSelect}{sel.path && (
      <div className="preview"><iframe key={`${sel.path}#${sel.page}`} title="pdf" src={`${fileUrl(sel.path)}#page=${sel.page + 1}&navpanes=0`} /></div>
    )}</>;
  } else if (r.preview === "slides") {
    const slides = extras as Slide[];
    const cur = slides[sel.page];
    body = (
      <>
        <select className="select" value={sel.page} onChange={(e) => sel.setPage(Number(e.target.value))}>
          {slides.map((s, i) => <option key={s.slide} value={i}>Slide {s.slide}{s.title ? ` · ${s.title.replace(/\n/g, " ")}` : ""}</option>)}
        </select>
        {cur && <div className="preview"><img src={fileUrl(cur.image)} alt={`slide ${cur.slide}`} /></div>}
      </>
    );
  } else if (r.preview === "audio") {
    body = <>{fileSelect}{sel.path && <audio key={sel.path} ref={(el) => { media.current = el; }} controls preload="metadata" src={fileUrl(sel.path)} />}</>;
  } else if (r.preview === "sounds") {
    const sounds = extras as Sound[];
    const cur = sounds.find((s) => norm(s.path) === sel.path);
    body = (
      <>
        <select className="select" value={sel.path} onChange={(e) => sel.setPath(e.target.value)}>
          {sounds.map((s) => <option key={s.file} value={norm(s.path)}>{s.truth.replace(/_/g, " ")} · {s.file}</option>)}
        </select>
        {sel.path && <audio key={sel.path} ref={(el) => { media.current = el; }} controls src={fileUrl(sel.path)} />}
        {cur && <p className="small muted">“{cur.file}” by {cur.uploader} · <a href={cur.url} target="_blank" rel="noreferrer">Freesound</a> · {cur.license}</p>}
      </>
    );
  } else if (r.preview === "video") {
    const vid = files[0]?.path;
    body = vid ? <video ref={(el) => { media.current = el; }} controls preload="metadata" src={fileUrl(vid)} style={{ marginTop: 12, borderRadius: 8 }} /> : null;
  }

  return (
    <div className="card">
      <h2>Source</h2>
      <div className="path">Volume · {r.volume}</div>
      {body}
    </div>
  );
}

/* ---------------- right panel: parsed output ---------------- */
function RightCard(props: { r: RecipeDetail; track: Track; files: FileItem[]; extras: unknown[]; sel: Sel }) {
  return (
    <div className="card">
      <h2 style={{ marginBottom: 6 }}>{PARSED_TITLE[props.r.preview]}</h2>
      <ParsedCard {...props} />
    </div>
  );
}

const PARSED_TITLE = { pdf: "Parsed output", slides: "Parsed output", audio: "Transcript", sounds: "What CLAP hears", video: "Scenes" } as const;

function ParsedCard({ r, track, files, extras, sel }: { r: RecipeDetail; track: Track; files: FileItem[]; extras: unknown[]; sel: Sel }) {
  const sub = {
    pdf: "ai_parse_document: layout elements on the page image it saved, coloured by type",
    slides: "ai_parse_document: layout elements on the slide image it saved, coloured by type",
    audio: track === "beta" ? "ai_transcribe: timestamped, speaker-labelled segments; click one to play from there" : "Whisper text per 30 s piece (each piece is one chunk); click one to play from there",
    sounds: "Zero-shot: the closest of 200 FSD50K labels to this clip",
    video: "Cut where consecutive keyframes stop looking alike; one caption per scene. Click to jump.",
  }[r.preview];
  return (
    <div>
      <div className="muted small">{sub}</div>
      {(r.preview === "pdf" || r.preview === "slides") && (
        <DocParsed r={r} path={r.preview === "slides" ? files[0]?.path ?? "" : sel.path} sel={sel} isSlides={r.preview === "slides"} />
      )}
      {r.preview === "audio" && sel.path && <SpeechParsed path={sel.path} track={track} sel={sel} />}
      {r.preview === "sounds" && sel.path && <SoundParsed path={sel.path} />}
      {r.preview === "video" && <SceneList scenes={extras as Scene[]} sel={sel} video={files[0]?.path ?? ""} />}
    </div>
  );
}

function DocParsed({ r, path, sel, isSlides }: { r: RecipeDetail; path: string; sel: Sel; isSlides: boolean }) {
  const [p, setP] = useState<ParsedPage | null>(null);
  const [err, setErr] = useState("");
  const [size, setSize] = useState<{ w: number; h: number } | null>(null);
  const [hl, setHl] = useState<number | null>(null);

  useEffect(() => {
    if (!path) return;
    setP(null); setErr(""); setSize(null);
    api.parsed(r.id, path, sel.page).then(setP).catch((e) => setErr(String(e.message ?? e)));
  }, [r.id, path, sel.page]);

  if (err) return <div className="error" style={{ marginTop: 12 }}>{err}</div>;
  if (!p) return <div className="empty"><Spinner /> Loading page…</div>;
  const unit = isSlides ? "Slide" : "Page";
  return (
    <>
      <div className="card-row" style={{ marginTop: 12 }}>
        <div className="pager">
          <button className="btn" disabled={sel.page <= 0} onClick={() => sel.setPage(sel.page - 1)}>‹</button>
          <span className="small">{unit} {p.page + 1} of {p.pages}</span>
          <button className="btn" disabled={sel.page >= p.pages - 1} onClick={() => sel.setPage(sel.page + 1)}>›</button>
        </div>
        <span className="score">{p.elements.length} elements</span>
      </div>
      <div className="legend">
        {Object.entries(p.counts).sort((a, b) => b[1] - a[1]).map(([t, n]) => (
          <span key={t}><i style={{ background: typeColor(t) }} />{t} · {n}</span>
        ))}
      </div>
      {p.image ? (
        <div className="overlay">
          <img src={fileUrl(p.image)} alt="page" onLoad={(e) => setSize({ w: e.currentTarget.naturalWidth, h: e.currentTarget.naturalHeight })} />
          {size && (
            <svg viewBox={`0 0 ${size.w} ${size.h}`} preserveAspectRatio="none">
              {p.elements.flatMap((el) => el.boxes.map((b, i) => (
                <rect key={`${el.id}-${i}`} x={b[0]} y={b[1]} width={b[2] - b[0]} height={b[3] - b[1]}
                      fill={typeColor(el.type)} fillOpacity={hl === el.id ? 0.45 : 0.22}
                      stroke={typeColor(el.type)} strokeOpacity={0.9} strokeWidth={hl === el.id ? 4 : 2}
                      onMouseEnter={() => setHl(el.id)} onMouseLeave={() => setHl(null)}>
                  <title>{el.type}: {el.text.slice(0, 160)}</title>
                </rect>
              )))}
            </svg>
          )}
        </div>
      ) : <div className="note" style={{ marginTop: 10 }}>No page image saved for this document (parse with imageOutputPath).</div>}
      <div className="ellist">
        {p.elements.map((el) => (
          <div key={el.id} className={`el${hl === el.id ? " hl" : ""}`} onMouseEnter={() => setHl(el.id)} onMouseLeave={() => setHl(null)}>
            <span className="tag" style={{ background: typeColor(el.type) }}>{el.type}</span>
            <span className="txt">{el.text || <i className="muted">(no text)</i>}</span>
          </div>
        ))}
      </div>
    </>
  );
}

function SpeechParsed({ path, track, sel }: { path: string; track: Track; sel: Sel }) {
  const [t, setT] = useState<Transcript | null>(null);
  useEffect(() => { setT(null); api.transcript(path, track).then(setT).catch(() => setT({ kind: "windows", items: [] })); }, [path, track]);
  if (!t) return <div className="empty"><Spinner /> Loading transcript…</div>;
  return (
    <>
      {t.kind === "segments" && t.coverage != null && (
        <p className="small" style={{ margin: "12px 0 4px" }}>
          Covered <b>{Math.round(t.coverage * 100)}%</b> of {t.duration_s?.toFixed(0)} s of audio
          {t.speakers ? <> · <b>{t.speakers}</b> speaker{t.speakers === 1 ? "" : "s"} detected</> : null}
          {t.coverage < 0.85 && <span className="muted"> · low coverage, some speech was likely skipped</span>}
        </p>
      )}
      <div className="ellist" style={{ maxHeight: 640 }}>
        {t.items.length === 0 && <div className="empty">No transcript for this file.</div>}
        {t.items.map((s, i) => (
          <div key={i} className="seg" onClick={() => s.start !== undefined && sel.jump(path, { t: s.start })}>
            <div className="score">
              {s.start !== undefined ? `${mmss(s.start)}–${mmss(s.end ?? s.start)}${s.speaker ? ` · speaker ${s.speaker}` : ""}` : s.label}
            </div>
            <div>{s.text}</div>
          </div>
        ))}
      </div>
    </>
  );
}

function SoundParsed({ path }: { path: string }) {
  const [d, setD] = useState<SoundLabels | null>(null);
  useEffect(() => { setD(null); api.soundLabels(path).then(setD).catch(() => {}); }, [path]);
  if (!d) return <div className="empty"><Spinner /> Loading…</div>;
  const max = Math.max(...d.top.map((x) => x.sim), 0.01);
  return (
    <>
      <p className="small" style={{ margin: "12px 0" }}>FSD50K label: <b>{(d.info.ground_truth ?? "").replace(/_/g, " ")}</b></p>
      {d.top.map((x) => (
        <div key={x.label} style={{ margin: "10px 0" }}>
          <div className="card-row small"><span>{x.label.replace(/_/g, " ")}</span><span className="score">{x.sim.toFixed(3)}</span></div>
          <div className="bar"><div style={{ width: `${(x.sim / max) * 100}%` }} /></div>
        </div>
      ))}
    </>
  );
}

function SceneList({ scenes, sel, video }: { scenes: Scene[]; sel: Sel; video: string }) {
  return (
    <div className="ellist" style={{ maxHeight: 760 }}>
      {scenes.map((s) => (
        <div key={s.scene} className="seg scene" onClick={() => sel.jump(video, { t: Number(s.at_s) })}>
          <img src={fileUrl(s.image)} alt="" loading="lazy" />
          <div>
            <div className="score">scene {s.scene} · {mmss(Number(s.at_s))}</div>
            <div className="small">{s.caption}</div>
          </div>
        </div>
      ))}
    </div>
  );
}

/* ---------------- search (left, below source) ---------------- */
function SearchCard({ r, track, sel }: { r: RecipeDetail; track: Track; sel: Sel }) {
  const [q, setQ] = useState(r.queries[0] ?? "");
  const [out, setOut] = useState<SearchOut | null>(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");
  const gpu = r.search !== "text";
  const [params] = useSearchParams();

  const run = async (text = q) => {
    if (!text.trim()) return;
    setQ(text); setBusy(true); setErr("");
    try { setOut(await api.search(r.id, text, track)); }
    catch (e) { setErr(String((e as Error).message ?? e)); }
    finally { setBusy(false); }
  };

  useEffect(() => {
    setOut(null); setQ(r.queries[0] ?? "");
    if (gpu) api.warmup(r.id).catch(() => {});
    const preset = params.get("q");              // /recipes/<id>?q=... runs a search on load (shareable link)
    if (preset) run(preset);
  }, [r.id]);
  useEffect(() => { setOut(null); }, [track]);

  return (
    <div className="card">
      <div className="card-row">
        <h2>Search</h2>
        {out && <span className="score">{fmtSeconds(out.seconds)}</span>}
      </div>
      <form className="searchbox" style={{ marginTop: 12 }} onSubmit={(e) => { e.preventDefault(); run(); }}>
        <input className="input" value={q} onChange={(e) => setQ(e.target.value)} placeholder="Ask about these files…" />
        <button className="btn primary" disabled={busy}>{busy ? <Spinner /> : "Search"}</button>
      </form>
      <div className="chips" style={{ marginTop: 10 }}>
        {r.queries.map((x) => <button key={x} className="chip" onClick={() => run(x)}>{x}</button>)}
      </div>
      {err && <div className="error" style={{ marginTop: 14 }}>{err}</div>}
      <div className="results">
        {out?.results.length === 0 && <div className="empty">No results.</div>}
        {out?.results.map((h) => <HitCard key={h.chunk_id} r={r} h={h} sel={sel} />)}
      </div>
    </div>
  );
}

function HitCard({ r, h, sel }: { r: RecipeDetail; h: Hit; sel: Sel }) {
  const m = h.metadata ?? {};
  const meta: string[] = [];
  let action: { label: string; go: () => void } | null = null;
  let thumb: string | null = null;

  if (r.id === "w2") { meta.push(m.element_type ?? "prep_search chunk"); action = { label: "Show on page", go: () => sel.jump(h.path, { page: Number(m.page_id ?? 0) }) }; }
  if (r.id === "research") {
    if (m.section) meta.push(m.section);
    if (m.kind) meta.push(m.kind);
    const pg = m.page_id ? Number(m.page_id) : 0;
    if (m.page_id) meta.push(`page ${pg + 1}`);
    action = { label: "Show on page", go: () => sel.jump(h.path, { page: pg }) };
  }
  if (r.id === "pptx") {
    const s = m.slide_number ? Number(m.slide_number) : (h.chunk_index !== null ? Number(h.chunk_index) + 1 : 1);
    if (m.slide_number) meta.push(`slide ${s}`);
    action = { label: "Show slide", go: () => sel.jump(h.path, { page: s - 1 }) };
  }
  if (r.id === "speech") {
    if (m.recording) meta.push(m.recording);
    if (m.speaker_ids) meta.push(`speakers ${m.speaker_ids}`);
    const t = m.start_s !== undefined ? Number(m.start_s) : undefined;
    if (t !== undefined) meta.push(`${mmss(t)}–${mmss(Number(m.end_s))}`); else if (m.word_start) meta.push(`words ${m.word_start}–${m.word_end}`);
    action = { label: t !== undefined ? `Play from ${mmss(t)}` : "Play clip", go: () => sel.jump(h.path, { t: t ?? 0 }) };
  }
  if (r.id === "sound") { if (m.license) meta.push(m.license); action = { label: "Play", go: () => sel.jump(h.path, { t: 0 }) }; }
  if (r.id === "video") {
    const t = Number(m.timestamp_s ?? 0);
    meta.push(mmss(t), `scene ${m.scene_id}`);
    thumb = m.frame_path ?? null;
    action = { label: `Jump to ${mmss(t)}`, go: () => sel.jump(h.path, { t }) };
  }
  const text = ["speech", "video"].includes(r.id) ? h.text.replace(/^\[[^\]]*\]\s*/, "") : h.text;

  return (
    <div className="hit">
      {thumb && <img className="thumb" src={fileUrl(thumb)} alt="" />}
      <div className="hit-main">
        <div className="hit-top"><b>{h.file}</b><span className="score">score {h.score.toFixed(3)}</span></div>
        <div className="hit-text">{text}</div>
        <div className="card-row" style={{ marginTop: 8 }}>
          <div className="meta">{meta.filter(Boolean).map((x) => <span key={x}>{x}</span>)}</div>
          {action && <button className="btn ghost small" onClick={action.go}>{action.label} →</button>}
        </div>
      </div>
    </div>
  );
}
