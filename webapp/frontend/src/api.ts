// Typed wrappers around the FastAPI backend.
export type Track = "ga" | "beta";

export interface TrackInfo { steps: string[]; table: string; index?: string }
/** One box in the stage map: a product (or a hint for our own custom steps) and the API it uses, linked to its doc. */
export interface StageBox { product: string; api: string; href: string; beta: boolean; model: { name: string; href: string } | null }
export interface Stage { name: string; boxes: StageBox[] }
export interface Recipe {
  id: string; num: string; label: string; title: string; blurb: string;
  search: "text" | "clap" | "clip"; preview: "pdf" | "slides" | "audio" | "sounds" | "video";
  ga: TrackInfo; beta: TrackInfo; stages: Stage[];
  counts: Partial<Record<Track, { chunks: number; files: number }>>;
}
export interface RecipeDetail extends Recipe {
  queries: string[]; source: { links: [string, string][]; license: string }; volume: string; volume_path: string; notebook_url: string | null;
}
export interface Hit {
  chunk_id: string; score: number; path: string; file: string; chunk_index: string | null;
  text: string; metadata: Record<string, string>;
}
export interface SearchOut { results: Hit[]; seconds: number; api: string }
export interface FileItem { name: string; path: string; size: number }
export interface ChunkRow { chunk_index: string; file: string; text: string; metadata: Record<string, string> }
export interface Status { endpoints: Record<string, string>; indexes: Record<string, { ready: boolean; rows: number }> }

async function req<T>(url: string, init?: RequestInit): Promise<T> {
  const r = await fetch(url, init);
  if (!r.ok) {
    let msg = r.statusText;
    try { msg = (await r.json()).detail ?? msg; } catch { /* not json */ }
    throw new Error(msg);
  }
  return r.json() as Promise<T>;
}

const json = (body: unknown): RequestInit => ({
  method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
});

export const api = {
  config: () => req<{ catalog: string; schema: string; host: string }>("/api/config"),
  recipes: () => req<Recipe[]>("/api/recipes"),
  recipe: (id: string) => req<RecipeDetail>(`/api/recipes/${id}`),
  status: () => req<Status>("/api/status"),
  files: (id: string) => req<FileItem[]>(`/api/recipes/${id}/files`),
  chunks: (id: string, track: Track) => req<ChunkRow[]>(`/api/recipes/${id}/chunks?track=${track}&limit=25`),
  extras: <T,>(id: string) => req<T[]>(`/api/recipes/${id}/extras`),
  warmup: (id: string) => req<{ warming: boolean }>(`/api/recipes/${id}/warmup`, { method: "POST" }),
  parsed: (id: string, path: string, page: number) =>
    req<ParsedPage>(`/api/recipes/${id}/parsed?path=${encodeURIComponent(path)}&page=${page}`),
  transcript: (path: string, track: Track) =>
    req<Transcript>(`/api/recipes/speech/transcript?path=${encodeURIComponent(path)}&track=${track}`),
  soundLabels: (path: string) => req<SoundLabels>(`/api/recipes/sound/labels?path=${encodeURIComponent(path)}`),
  search: (id: string, query: string, track: Track) => req<SearchOut>(`/api/recipes/${id}/search`, json({ query, track, k: 5 })),
  parse: (file: File) => { const f = new FormData(); f.append("file", file); return req<ParseOut>("/api/rest/parse", { method: "POST", body: f }); },
  notebookUrl: (num: string) => req<{ url: string | null }>(`/api/notebooks/${num}`),
  parseSample: (path: string) => req<ParseOut>("/api/rest/parse-sample", json({ path })),
  extract: (parse_id: string, fields: string[]) => req<ExtractOut>("/api/rest/extract", json({ parse_id, fields })),
  classify: (parse_id: string, labels: string[]) => req<ClassifyOut>("/api/rest/classify", json({ parse_id, labels })),
  decideQuestions: () => req<Record<string, { type: string; instructions: string }>>("/api/rest/decide-questions"),
  decide: (parse_id: string) => req<DecideOut>("/api/rest/decide", json({ parse_id })),
};

export interface ParseOut { parse_id: string; seconds: number; pages: number; elements: { id: number; type: string; text: string }[]; errors: unknown; api: string }
export interface ExtractOut { seconds: number; response: Record<string, { value: unknown; confidence_score?: number } | unknown>; api: string }
export interface ClassifyOut { seconds: number; response: { value?: string; confidence_score?: number }[] | { value?: string; confidence_score?: number }; api: string }
export interface DecideAnswer { type: "noul" | "choice" | "score"; probability?: number; choice?: string; confidence?: number; score?: number; legend?: Record<string, string> }
export interface DecideOut { seconds: number; answers: Record<string, DecideAnswer> | null; api: string }

// v= changes when served files change (e.g. audio leveling), so browsers drop their cached copy
export const fileUrl = (path: string) => `/api/file?path=${encodeURIComponent(path.replace("dbfs:", ""))}&v=2`;
export const fmtSeconds = (s: number) => (s < 1 ? `${Math.round(s * 1000)} ms` : `${s.toFixed(1)} s`);

export interface ParsedElement { id: number; type: string; text: string; boxes: number[][] }
export interface ParsedPage { pages: number; page: number; image: string | null; elements: ParsedElement[]; counts: Record<string, number> }
export interface Transcript {
  kind: "segments" | "pieces" | "windows"; duration_s?: number; coverage?: number | null; speakers?: number;
  items: { start?: number; end?: number; speaker?: string | null; label?: string; text: string }[];
}
export interface SoundLabels { top: { label: string; sim: number }[]; info: Record<string, string> }

// Element-type colours, same as the original Streamlit app / notebooks.
export const TYPE_COLORS: Record<string, string> = {
  title: "#FF5722", section_header: "#616161", text: "#2196F3", table: "#4CAF50", figure: "#9C27B0",
  caption: "#E91E63", page_header: "#FFC107", page_footer: "#9E9E9E", page_number: "#9E9E9E",
  footnote: "#00BCD4", list: "#00BCD4",
};
export const typeColor = (t: string) => TYPE_COLORS[t] ?? "#646464";
