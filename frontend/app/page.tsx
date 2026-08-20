"use client";

import { Fragment, useEffect, useRef, useState } from "react";
import { tableFromTsv, workbookFromTables } from "../lib/xlsx";

const API_BASE = process.env.NEXT_PUBLIC_API_BASE ?? "http://localhost:8000";

type Level = { id: string; label: string; board_id: string; grade: string; subjects: string[] };

type Cfg = {
  tsv_languages?: string[];
  tsv_models?: string[];
  levels?: Level[];
  extraction_modes?: { id: string; label: string }[];
  pdf_source_types?: { id: string; label: string }[];
  question_selections: string[];
  tsv_columns?: string[];
  /** True when the backend has APP_PASSWORD set and gates the API. */
  auth_required?: boolean;
  /** True when the backend holds its own OpenAI API key. */
  server_key_configured?: boolean;
  /** How many API key slots the backend has filled in. */
  server_key_count?: number;
  /** LLM provider (always "openai"). */
  llm_provider?: string;
  max_upload_mb?: number;
  kannada_extraction_model?: string;
  kannada_correction_model?: string;
  gemini_configured?: boolean;
};

const LANGUAGE_LABELS: Record<string, string> = {
  auto: "Auto-detect (printed medium)",
  en: "English medium — all subjects",
  kn: "Kannada medium — all subjects",
  hi: "Hindi medium",
  ta: "Tamil", te: "Telugu",
  mr: "Marathi", ur: "Urdu", sa: "Sanskrit", ml: "Malayalam", bn: "Bengali",
  gu: "Gujarati", pa: "Punjabi", or: "Odia", as: "Assamese",
};

const SCHOOL_SUBJECTS = [
  "Kannada", "English", "Hindi", "Mathematics", "Science", "Social Science", "Sanskrit",
];

const FALLBACK_LEVELS: Level[] = [
  { id: "CLASS5", label: "Class 5", board_id: "KARNATAKA_STATE", grade: "5", subjects: SCHOOL_SUBJECTS },
  { id: "CLASS6", label: "Class 6", board_id: "KARNATAKA_STATE", grade: "6", subjects: SCHOOL_SUBJECTS },
  { id: "CLASS7", label: "Class 7", board_id: "KARNATAKA_STATE", grade: "7", subjects: SCHOOL_SUBJECTS },
  { id: "CLASS8", label: "Class 8", board_id: "KARNATAKA_STATE", grade: "8", subjects: SCHOOL_SUBJECTS },
  { id: "CLASS9", label: "Class 9", board_id: "KARNATAKA_STATE", grade: "9", subjects: SCHOOL_SUBJECTS },
  { id: "SSLC", label: "SSLC — Class 10", board_id: "KARNATAKA_STATE", grade: "10", subjects: SCHOOL_SUBJECTS },
  { id: "PUC1", label: "1st PUC — Class 11", board_id: "KARNATAKA_PUC", grade: "11",
    subjects: ["Physics", "Chemistry", "Mathematics", "Biology", "Accountancy", "Business Studies", "Economics", "Computer Science", "Statistics", "History", "Political Science", "Kannada", "English", "Hindi"] },
  { id: "PUC2", label: "2nd PUC — Class 12", board_id: "KARNATAKA_PUC", grade: "12",
    subjects: ["Physics", "Chemistry", "Mathematics", "Biology", "Accountancy", "Business Studies", "Economics", "Computer Science", "Statistics", "History", "Political Science", "Kannada", "English", "Hindi"] },
];

export default function Home() {
  const [apiUp, setApiUp] = useState<boolean | null>(null);
  const [cfg, setCfg] = useState<Cfg | null>(null);

  useEffect(() => {
    fetch(`${API_BASE}/api/config`)
      .then((r) => (r.ok ? r.json() : Promise.reject()))
      .then((c) => { setApiUp(true); setCfg(c); })
      .catch(() => setApiUp(false));
  }, []);

  return (
    <div className="mx-auto w-full max-w-7xl px-4 py-8 lg:px-8">
      <header className="mb-5">
        <h1 className="text-2xl font-semibold tracking-tight">ODEE Content Extractor</h1>
        <p className="mt-1 text-sm text-muted">
          Extract Kannada-medium textbooks in Kannada and English-medium textbooks in English.
          Medium is independent of subject — do not mix the two.
        </p>
        {apiUp === false && (
          <div className="mt-3 rounded-lg border border-red-300 bg-red-50 px-4 py-2 text-sm text-red-700 dark:border-red-900 dark:bg-red-950/40 dark:text-red-300">
            Cannot reach the API at <code>{API_BASE}</code>. Start it:{" "}
            <code>uvicorn backend.main:app --port 8000</code>
          </div>
        )}
      </header>

      <TsvMode cfg={cfg} />
    </div>
  );
}

/* ============================================================= */
/* Karnataka Board TSV mode                                       */
/* ============================================================= */

type TsvResult = {
  tsv: string;
  columns: string[];
  rows: Record<string, string>[];
  count: number;
  chapters?: number;
  requests?: number;
  /** Non-fatal problems, each tagged with what actually went wrong. */
  warnings?: { kind: "truncated" | "missing_options" | "request_failed" | "target_shortfall" | string; message: string }[];
  tokens?: { prompt: number; completion: number; total: number };
  diagrams?: { filename: string; url: string }[];
  pdf_source_type?: "textbook" | "lba" | string;
};

/** One PDF in a batch run: its own editable chapter name, run status and result.
 *  The result (tsv/columns/rows) is kept on the file itself — nothing is
 *  saved to disk until the user views it and chooses to download it. */
type BatchFile = {
  id: string;
  file: File | null;
  sourceName: string;
  sourceSize: number;
  chapter: string;
  status: "pending" | "running" | "done" | "error";
  count?: number;
  warnings?: number;
  warningDetails?: { kind: string; message: string }[];
  errorMsg?: string;
  tsv?: string;
  columns?: string[];
  rows?: Record<string, string>[];
};

/** One subject's accumulated chapters — the unit that becomes one export sheet. */
type SubjectEntry = { chapter: string; tsv: string; rows: number };

/** A dismissible, auto-expiring status banner — one per completed/failed batch file. */
type Notice = { id: string; kind: "success" | "error"; message: string };

type PersistedBatchState = {
  files: Omit<BatchFile, "file">[];
  subjectSheets: Record<string, SubjectEntry[]>;
};

const BATCH_DB = "odee-extractor";
const BATCH_STORE = "state";
const BATCH_KEY = "completed-batches-v1";

function openBatchDb(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const request = indexedDB.open(BATCH_DB, 1);
    request.onupgradeneeded = () => {
      if (!request.result.objectStoreNames.contains(BATCH_STORE)) request.result.createObjectStore(BATCH_STORE);
    };
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
}

async function loadBatchState(): Promise<PersistedBatchState | null> {
  const db = await openBatchDb();
  try {
    return await new Promise((resolve, reject) => {
      const request = db.transaction(BATCH_STORE, "readonly").objectStore(BATCH_STORE).get(BATCH_KEY);
      request.onsuccess = () => resolve((request.result as PersistedBatchState | undefined) ?? null);
      request.onerror = () => reject(request.error);
    });
  } finally { db.close(); }
}

async function saveBatchState(state: PersistedBatchState): Promise<void> {
  const db = await openBatchDb();
  try {
    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction(BATCH_STORE, "readwrite");
      tx.objectStore(BATCH_STORE).put(state, BATCH_KEY);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
  } finally { db.close(); }
}

/** Name a chapter's export after what it holds, so files stay tellable apart.
 *  Strips only genuinely unsafe characters — an allowlist like \p{L}\p{N}
 *  would drop the combining marks that Indic scripts are built from. */
function buildExportFilename(subject: string, chapter: string, classValue: string, ext: string): string {
  const parts = [subject, chapter].filter((p) => p && p.trim());
  if (classValue.trim()) parts.push(`Class${classValue.trim()}`);
  const clean = (p: string) => {
    // eslint-disable-next-line no-control-regex
    let s = p.replace(/[\\/:*?"<>|\u0000-\u001f]+/g, "");
    while (s.includes("..")) s = s.replace(/\.\./g, "");
    return s.trim().replace(/\s+/g, "-").replace(/^[._-]+|[._-]+$/g, "");
  };
  const stem = parts.map(clean).filter(Boolean).join("_").replace(/_{2,}/g, "_");
  return `${(stem || "karnataka_questions").slice(0, 120)}.${ext}`;
}

/** Strip a filename down to a plausible chapter name: no extension, no
 *  leading "01_"/"1." numbering, underscores/dashes turned into spaces. */
function deriveChapterName(filename: string): string {
  let name = filename.replace(/\.[^./\\]+$/, "");
  name = name.replace(/^[\s\-_.]*\d+[\s\-_.]*/, "");
  name = name.replace(/[_\-.]+/g, " ").replace(/\s+/g, " ").trim();
  return name || filename;
}

function TsvMode({ cfg }: { cfg: Cfg | null }) {
  const levels = cfg?.levels ?? FALLBACK_LEVELS;
  const [uploadMode] = useState<"single" | "batch">("batch");
  const [file, setFile] = useState<File | null>(null);
  const [levelId, setLevelId] = useState("CLASS5");
  const [classValue, setClassValue] = useState("5");
  const [boardId, setBoardId] = useState("KARNATAKA_STATE");
  const [subject, setSubject] = useState("English");
  const [chapter, setChapter] = useState("");
  const [selection, setSelection] = useState("All Questions");
  const [pdfSourceType, setPdfSourceType] = useState("auto");
  const [language, setLanguage] = useState("auto");
  const [model, setModel] = useState("gpt-4o");
  const [password, setPassword] = useState("");
  const [maxTokens, setMaxTokens] = useState(16000);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<TsvResult | null>(null);
  const [view, setView] = useState<"table" | "raw">("table");
  const fileInput = useRef<HTMLInputElement>(null);



  // Batch mode: a queue of PDFs processed one at a time (never concurrently,
  // so results never mix), accumulated per-subject for a combined export.
  const [batchFiles, setBatchFiles] = useState<BatchFile[]>([]);
  const [batchRunning, setBatchRunning] = useState(false);
  const [batchProgress, setBatchProgress] = useState<{ done: number; total: number } | null>(null);
  const [subjectSheets, setSubjectSheets] = useState<Record<string, SubjectEntry[]>>({});
  const [batchHydrated, setBatchHydrated] = useState(false);
  const [notices, setNotices] = useState<Notice[]>([]);
  // Which batch file's questions are currently expanded for review — a file
  // is only ever downloaded after being viewed here.
  const [viewingId, setViewingId] = useState<string | null>(null);
  const stopRequested = useRef(false);

  function pushNotice(kind: Notice["kind"], message: string) {
    const id = `${Date.now()}-${Math.random().toString(36).slice(2)}`;
    setNotices((prev) => [...prev, { id, kind, message }]);
    setTimeout(() => setNotices((prev) => prev.filter((n) => n.id !== id)), 8000);
  }

  function dismissNotice(id: string) {
    setNotices((prev) => prev.filter((n) => n.id !== id));
  }

  // Persist the extracted result so it survives page reloads, browser-tab
  // switches, and Fast Refresh — it is not lost until a new run or "Clear".
  useEffect(() => {
    try {
      const saved = localStorage.getItem("odee_tsv_result");
      if (saved) setResult(JSON.parse(saved) as TsvResult);
      const savedPw = localStorage.getItem("odee_access_password");
      if (savedPw) setPassword(savedPw);
    } catch { /* ignore corrupt/oversized storage */ }
  }, []);

  // Remember the access password so it is entered once, not once per run.
  useEffect(() => {
    try {
      if (password) localStorage.setItem("odee_access_password", password);
      else localStorage.removeItem("odee_access_password");
    } catch { /* storage unavailable — keep it in memory only */ }
  }, [password]);

  // Every gated call carries the shared password.
  function authHeaders(extra: Record<string, string> = {}): Record<string, string> {
    return password ? { ...extra, "X-Access-Password": password } : extra;
  }



  useEffect(() => {
    try {
      if (result) localStorage.setItem("odee_tsv_result", JSON.stringify(result));
    } catch { /* storage full — keep it in memory only */ }
  }, [result]);

  // Bulk output can exceed localStorage's small quota, so completed chapters
  // and combined sheets live in IndexedDB and survive navigation/reloads.
  useEffect(() => {
    loadBatchState()
      .then((saved) => {
        if (saved) {
          setBatchFiles(saved.files.map((f) => ({
            ...f, file: null, status: "done",
            sourceName: f.sourceName || "Stored PDF",
            sourceSize: f.sourceSize || 0,
          })));
          setSubjectSheets(saved.subjectSheets ?? {});
        }
      })
      .catch(() => { /* storage unavailable: retain in-memory behavior */ })
      .finally(() => setBatchHydrated(true));
  }, []);

  useEffect(() => {
    if (!batchHydrated) return;
    const completed = batchFiles
      .filter((f) => f.status === "done" && !!f.tsv)
      .map((f) => {
        const { file, ...persisted } = f;
        void file;
        return persisted;
      });
    saveBatchState({ files: completed, subjectSheets }).catch(() => {});
  }, [batchFiles, subjectSheets, batchHydrated]);

  function clearResult() {
    setResult(null);
    try { localStorage.removeItem("odee_tsv_result"); } catch { /* ignore */ }
  }

  const selections = cfg?.question_selections ?? [
    "All Questions", "Only 1 Mark", "Only 2-5 Marks", "MCQs Only", "Long Answers Only",
  ];
  const pdfSourceTypes = cfg?.pdf_source_types ?? [
    { id: "auto", label: "Auto-detect (textbook vs LBA / Q&A booklet)" },
    { id: "textbook", label: "Textbook chapter — generate up to ~100 questions" },
    { id: "lba", label: "LBA / Q&A booklet — copy printed Q&A only" },
  ];
  const tsvLanguages = cfg?.tsv_languages ?? ["auto", "en", "kn", "hi", "ta", "te", "mr", "ur", "sa", "ml", "bn", "gu", "pa", "or", "as"];
  const models = cfg?.tsv_models ?? ["gpt-4o", "gpt-4o-mini", "gpt-4.1-mini", "gpt-4.1"];
  const activeLevel = levels.find((l) => l.id === levelId) ?? levels[0];
  const settingsLocked = batchFiles.some((f) => f.status === "running");
  const subjectChoices = activeLevel.subjects.includes(subject)
    ? activeLevel.subjects
    : [subject, ...activeLevel.subjects];

  function onLevelChange(id: string) {
    setLevelId(id);
    const lv = levels.find((l) => l.id === id);
    if (lv) {
      setClassValue(lv.grade);
      setBoardId(lv.board_id);
      if (!lv.subjects.includes(subject)) setSubject(lv.subjects[0] ?? subject);
    }
  }

  // The Class field is what actually varies per chapter PDF upload, so
  // board_id is derived FROM it — not from a separately-set Level dropdown
  // that's easy to leave on its default (e.g. typing Class=11 for a PUC1
  // chapter while Level is still sitting on SSLC would otherwise stamp every
  // row with board_id=KARNATAKA_STATE instead of KARNATAKA_PUC).
  function onClassChange(value: string) {
    setClassValue(value);
    const lv = levels.find((l) => l.grade === value.trim());
    if (lv) {
      setLevelId(lv.id);
      setBoardId(lv.board_id);
      if (!lv.subjects.includes(subject)) setSubject(lv.subjects[0] ?? subject);
    }
  }

  /** Every /api/extract_tsv call (single or one step of a batch) shares this shape. */
  function buildExtractFormData(f: File, chapterName: string): FormData {
    const fd = new FormData();
    fd.append("file", f);
    fd.append("class_value", classValue);
    fd.append("board_id", boardId);
    fd.append("subject", subject);
    fd.append("chapter_name", chapterName);
    fd.append("question_selection", selection);
    fd.append("pdf_source_type", pdfSourceType);
    fd.append("mode", "complete");
    fd.append("language", language);
    fd.append("model", model);
    fd.append("max_tokens", String(maxTokens));
    return fd;
  }

  async function run() {
    if (!file) return;
    if (cfg?.auth_required && !password.trim()) {
      setError("An access password is required.");
      return;
    }
    setLoading(true); setError(null); setResult(null);
    try {
      const res = await fetch(`${API_BASE}/api/extract_tsv`, {
        method: "POST", body: buildExtractFormData(file, chapter), headers: authHeaders(),
      });
      if (!res.ok) throw new Error(await readError(res));
      setResult(await res.json());
      setView("table");
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setLoading(false);
    }
  }

  /* --------------------------------------------------------------- */
  /* Batch mode: many PDFs, one subject, processed strictly in order.  */
  /* --------------------------------------------------------------- */

  function addBatchFiles(incoming: FileList | File[]) {
    if (batchRunning) return;
    const pdfs = Array.from(incoming).filter((f) => f.name.toLowerCase().endsWith(".pdf"));
    if (!pdfs.length) return;
    setBatchProgress(null);
    setBatchFiles((prev) => {
      // Once the previous queue is complete, a new selection starts a fresh
      // batch. This prevents persisted results from an earlier upload being
      // displayed or exported together with the newly selected PDFs.
      const base = prev.some((f) => f.status === "pending" || f.status === "running") ? prev : [];
      return [
      ...base,
      ...pdfs.map((f) => ({
        id: `${f.name}-${f.size}-${Math.random().toString(36).slice(2)}`,
        file: f,
        sourceName: f.name,
        sourceSize: f.size,
        chapter: deriveChapterName(f.name),
        status: "pending" as const,
      })),
    ];
    });
    if (pdfs.length) {
      setViewingId(null);
      setSubjectSheets((prev) => {
        const next = { ...prev };
        delete next[subject];
        return next;
      });
    }
  }

  function removeBatchFile(id: string) {
    setBatchFiles((prev) => prev.filter((f) => f.id !== id));
  }

  function clearBatchFiles() {
    setBatchFiles([]);
    setBatchProgress(null);
  }

  function updateBatchChapter(id: string, value: string) {
    setBatchFiles((prev) => prev.map((f) => (f.id === id ? { ...f, chapter: value } : f)));
  }

  function stopBatch() {
    stopRequested.current = true;
  }

  function chapterWorkbook(bf: BatchFile): Blob {
    if (bf.columns && bf.columns.length > 0) {
      return workbookFromTables([{ name: "Questions", columns: bf.columns, rows: bf.rows ?? [] }]);
    }
    if (bf.tsv) {
      const table = tableFromTsv(bf.tsv);
      return workbookFromTables([{ name: "Questions", ...table }]);
    }
    throw new Error("nothing to download — extract the chapter first");
  }

  function downloadBatchFile(bf: BatchFile) {
    const filename = buildExportFilename(subject, bf.chapter, classValue, "xlsx");
    try {
      triggerDownload(chapterWorkbook(bf), filename);
      pushNotice("success", `⬇️ ${filename} downloaded`);
    } catch (e) {
      pushNotice("error", `${bf.sourceName}: could not save the Excel file — ${e instanceof Error ? e.message : String(e)}`);
    }
  }

  /** Runs every queued PDF one after another — never in parallel — so one
   *  chapter's questions can never end up interleaved with another's. Each
   *  finished chapter's result is kept on the file itself (viewable in the
   *  table) and nothing is saved to disk yet — the user reviews it and clicks
   *  "Download" when ready. Each file's outcome is recorded independently;
   *  one failure does not stop the rest of the queue. On completion, this
   *  batch's successful chapters also become the current subject's sheet
   *  (replacing any earlier run for the same subject), ready to combine with
   *  other subjects' sheets in the optional combined export. */
  async function runBatch() {
    if (batchFiles.length === 0 || batchRunning) return;
    if (cfg?.auth_required && !password.trim()) {
      setError("An access password is required.");
      return;
    }
    const queue = batchFiles.filter((f) => f.status !== "done" && f.file);
    if (queue.length === 0) {
      setError("Completed results are already stored. Add or reselect a PDF to extract another file.");
      return;
    }
    setBatchRunning(true); setError(null); stopRequested.current = false;
    // A run owns only the PDFs in its current queue. Never seed it with TSV
    // from a previous run for the same subject.
    const collected: SubjectEntry[] = [];
    setBatchProgress({ done: 1, total: queue.length });

    for (let i = 0; i < queue.length; i++) {
      if (stopRequested.current) break;
      const bf = queue[i];
      setBatchProgress({ done: i + 1, total: queue.length });
      setBatchFiles((prev) => prev.map((f) => (f.id === bf.id ? { ...f, status: "running" } : f)));
      try {
        const res = await fetch(`${API_BASE}/api/extract_tsv`, {
          method: "POST", body: buildExtractFormData(bf.file!, bf.chapter), headers: authHeaders(),
        });
        if (!res.ok) throw new Error(await readError(res));
        const data: TsvResult = await res.json();
        collected.push({ chapter: bf.chapter, tsv: data.tsv, rows: data.count });
        setBatchFiles((prev) => prev.map((f) => (f.id === bf.id
          ? {
            ...f, status: "done", count: data.count, warnings: data.warnings?.length ?? 0,
            warningDetails: data.warnings ?? [],
            tsv: data.tsv, columns: data.columns, rows: data.rows,
          }
          : f)));

        const questionWord = data.count === 1 ? "question" : "questions";
        pushNotice("success", `✓ ${bf.sourceName} extracted — ${data.count} ${questionWord}. View it below, then download when ready.`);
      } catch (e) {
        const msg = e instanceof Error ? e.message : String(e);
        setBatchFiles((prev) => prev.map((f) => (f.id === bf.id
          ? { ...f, status: "error", errorMsg: msg }
          : f)));
        pushNotice("error", `${bf.sourceName} failed: ${msg}`);
      }
      setBatchProgress({ done: i + 1, total: queue.length });
    }

    if (collected.length > 0) {
      setSubjectSheets((prev) => ({ ...prev, [subject]: collected }));
    }
    setBatchRunning(false);
    setBatchProgress(null);
  }

  function downloadCombinedWorkbook() {
    const tables = Object.entries(subjectSheets).map(([subj, entries]) => {
      const parsed = entries.map((entry) => tableFromTsv(entry.tsv));
      const columns = parsed.find((table) => table.columns.length > 0)?.columns ?? [];
      return { name: subj, columns, rows: parsed.flatMap((table) => table.rows) };
    }).filter((sheet) => sheet.columns.length > 0);
    if (tables.length === 0) {
      setError("Nothing to download yet — extract at least one chapter first.");
      return;
    }
    try {
      const label = classValue.trim() ? `Class${classValue.trim()}` : "combined";
      triggerDownload(workbookFromTables(tables), `${label}_questions_by_subject.xlsx`);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }

  function clearCombinedSheets() {
    setSubjectSheets({});
  }

  function exportName(ext: string) {
    return buildExportFilename(subject, chapter, classValue, ext);
  }

  function downloadExcel() {
    if (!result) return;
    try {
      const table = result.columns?.length
        ? { name: "Questions", columns: result.columns, rows: result.rows ?? [] }
        : { name: "Questions", ...tableFromTsv(result.tsv) };
      triggerDownload(workbookFromTables([table]), exportName("xlsx"));
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }

  function downloadTsv() {
    if (!result) return;
    triggerDownload(
      new Blob([result.tsv], { type: "text/tab-separated-values" }),
      exportName("tsv"),
    );
  }

  return (
    <div className="space-y-4">
      <Toasts items={notices} onDismiss={dismissNotice} />
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-[340px_1fr]">
      <aside className="rounded-xl border border-border bg-card p-5 shadow-sm">
        <h2 className="mb-3 text-sm font-semibold uppercase tracking-wide text-muted">
          {uploadMode === "batch" ? "Batch details (applies to every file)" : "Chapter details"}
        </h2>
        <div className="space-y-3">
          <Field label="Level / Board">
            <select className="input" value={levelId} onChange={(e) => onLevelChange(e.target.value)} disabled={settingsLocked}>
              {levels.map((l) => <option key={l.id} value={l.id}>{l.label}</option>)}
            </select>
          </Field>
          <div className="grid grid-cols-2 gap-3">
            <Field label="Class">
              <select className="input" value={classValue} onChange={(e) => onClassChange(e.target.value)} disabled={settingsLocked}>
                {levels.map((l) => <option key={l.id} value={l.grade}>{l.grade}</option>)}
              </select>
            </Field>
            <Field label="Subject">
              <select className="input" value={subject} onChange={(e) => setSubject(e.target.value)} disabled={settingsLocked}>
                {subjectChoices.map((s) => <option key={s} value={s}>{s}</option>)}
              </select>
            </Field>
          </div>
          <Field label="Textbook medium">
            <select
              className="input"
              value={language}
              onChange={(e) => {
                const next = e.target.value;
                setLanguage(next);
                if (next === "kn") {
                  setModel(cfg?.kannada_extraction_model ?? "gemini-2.5-flash");
                } else if (next === "en") {
                  setModel("gpt-4o");
                }
              }}
              disabled={settingsLocked}
            >
              {tsvLanguages.map((l) => <option key={l} value={l}>{LANGUAGE_LABELS[l] ?? l}</option>)}
            </select>
            <p className="mt-1 text-xs text-muted">Kannada medium uses <code>gemini-2.5-flash</code> to read and extract questions, then <code>gpt-4o</code> to correct Kannada wording. English medium stays on the current GPT-4o pipeline.</p>
          </Field>

          {uploadMode === "single" && (
            <Field label="Chapter name"><input className="input" placeholder="e.g. Company Accounts" value={chapter} onChange={(e) => setChapter(e.target.value)} /></Field>
          )}
          <Field label="PDF type">
            <select className="input" value={pdfSourceType} onChange={(e) => setPdfSourceType(e.target.value)} disabled={settingsLocked}>
              {pdfSourceTypes.map((t) => <option key={t.id} value={t.id}>{t.label}</option>)}
            </select>
            <p className="mt-1 text-xs text-muted">
              Choose <strong>LBA / Q&amp;A booklet</strong> for a separate questions-and-answers PDF (copies only printed Q&amp;A).
              Choose <strong>Textbook chapter</strong> for a lesson PDF (generates up to ~100 grounded questions).
              Auto-detect picks based on the file layout.
            </p>
          </Field>
          <Field label="Question selection">
            <select className="input" value={selection} onChange={(e) => setSelection(e.target.value)}>
              {selections.map((s) => <option key={s} value={s}>{s}</option>)}
            </select>
          </Field>
          <Field label="Extraction mode">
            <select className="input" value="complete" disabled>
              <option value="complete">
                {pdfSourceType === "lba"
                  ? "LBA copy — printed questions & answers only"
                  : "Maximum — keep generating until about 100 questions"}
              </option>
            </select>
            <p className="mt-1 text-xs text-muted">
              {pdfSourceType === "lba"
                ? "Copies every printed question and answer from the Q&A PDF into all 17 TSV columns (easy_explanation and memory_tip are generated from the printed answer). Does not invent extra questions."
                : <>Copies printed Q&amp;A, splits the full chapter into parts, then keeps generating grounded questions until about <strong>100</strong>. Long explanations are filled after the list is built. Expect several minutes.</>}
            </p>
          </Field>
          <hr className="border-border" />
          <Field label="Model">
            <input className="input" list="model-presets" value={model} onChange={(e) => setModel(e.target.value)} />
            <datalist id="model-presets">
              {models.map((m) => <option key={m} value={m} />)}
            </datalist>
            <p className="mt-1 text-xs text-muted">Kannada medium defaults to <code>gemini-2.5-flash</code>. English medium defaults to <code>gpt-4o</code>. Wording correction for Kannada always uses GPT-4o.</p>
          </Field>
          <Field label={`Max output tokens: ${maxTokens}`}>
            <input type="range" min={4000} max={16000} step={2000} value={maxTokens}
              onChange={(e) => setMaxTokens(Number(e.target.value))} className="w-full" />
            <p className="mt-1 text-xs text-muted">gpt-4o allows at most 16,384 output tokens. More questions come from extra requests, not a larger cap.</p>
          </Field>
          {cfg?.auth_required && (
            <Field label="Access password">
              <input className="input" type="password" placeholder="••••••••" value={password}
                onChange={(e) => setPassword(e.target.value)} />
              <p className="mt-1 text-xs text-muted">Required to use this tool. Remembered on this device.</p>
            </Field>
          )}
          {cfg && !cfg.server_key_configured && (
            <p className="rounded-lg border border-amber-300 bg-amber-50 px-3 py-2 text-xs text-amber-800 dark:border-amber-900 dark:bg-amber-950/40 dark:text-amber-300">
              The server has no API key configured, so extraction will
              fail. Set <code>OPENAI_API_KEY</code>, <code>AZURE_OPENAI_API_KEY</code>, or <code>GEMINI_API_KEY</code> in the backend .env file.
            </p>
          )}
          {cfg && cfg.llm_provider === "azure" && language !== "kn" && (
              <p className="rounded-lg border border-emerald-300 bg-emerald-50 px-3 py-2 text-xs text-emerald-800 dark:border-emerald-900 dark:bg-emerald-950/40 dark:text-emerald-300">
              Using Azure OpenAI as the extraction provider.
            </p>
          )}
          {language === "kn" && (
            <p className="rounded-lg border border-emerald-300 bg-emerald-50 px-3 py-2 text-xs text-emerald-800 dark:border-emerald-900 dark:bg-emerald-950/40 dark:text-emerald-300">
              Kannada medium: Gemini 2.5 Flash extracts questions. GPT-4o corrects Kannada wording.
              {cfg && cfg.gemini_configured === false ? " Set GEMINI_API_KEY in the backend .env before extracting." : ""}
            </p>
          )}
          {cfg && (cfg.server_key_count ?? 0) > 1 && (
            <p className="rounded-lg border border-emerald-300 bg-emerald-50 px-3 py-2 text-xs text-emerald-800 dark:border-emerald-900 dark:bg-emerald-950/40 dark:text-emerald-300">
              Extracting with {cfg.server_key_count} API keys in parallel — large
              textbooks process faster since each key carries its own rate limit.
            </p>
          )}
        </div>
      </aside>

      <main className="space-y-5">
        {uploadMode === "single" ? (
          <>
            <Dropzone file={file} setFile={setFile} inputRef={fileInput} />

            <div className="flex flex-wrap items-center gap-3">
              <button onClick={run} disabled={loading || !file}
                className="rounded-lg bg-brand px-5 py-2.5 text-sm font-semibold text-white shadow-sm transition hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-50">
                {loading ? "Extracting… (this can take several minutes)" : "🔎 Extract to TSV"}
              </button>
              {result && (
                <>
                  <button type="button" onClick={downloadExcel} className="rounded-lg border border-border bg-card px-5 py-2.5 text-sm font-semibold shadow-sm transition hover:border-brand">⬇️ Excel (.xlsx)</button>
                  <button type="button" onClick={downloadTsv} className="rounded-lg border border-border bg-card px-5 py-2.5 text-sm font-semibold shadow-sm transition hover:border-brand">⬇️ TSV</button>
                  <button onClick={clearResult} className="rounded-lg border border-border bg-card px-4 py-2.5 text-sm font-medium text-muted shadow-sm transition hover:border-red-400 hover:text-red-500">Clear</button>
                </>
              )}
            </div>
          </>
        ) : (
          <BatchPanel
            batchFiles={batchFiles}
            batchRunning={batchRunning}
            subjectSheets={subjectSheets}
            currentSubject={subject}
            viewingId={viewingId}
            onAddFiles={addBatchFiles}
            onRemoveFile={removeBatchFile}
            onChapterChange={updateBatchChapter}
            onRun={runBatch}
            onStop={stopBatch}
            onClearFiles={clearBatchFiles}
            onToggleView={(id) => setViewingId((prev) => (prev === id ? null : id))}
            onDownloadFile={downloadBatchFile}
            onDownloadCombined={downloadCombinedWorkbook}
            onClearCombined={clearCombinedSheets}
          />
        )}

        {error && (
          <div className="rounded-lg border border-red-300 bg-red-50 px-4 py-3 text-sm text-red-700 dark:border-red-900 dark:bg-red-950/40 dark:text-red-300">{error}</div>
        )}

        {uploadMode === "single" && result && (
          <>
            {result.warnings && result.warnings.length > 0 && (() => {
              // Group by kind so each problem gets its own accurate heading —
              // "no options" is a model-compliance issue, not a truncation
              // issue, and showing it under a "cut off" banner sends people
              // to fix the wrong knob.
              const groups: Record<string, { kind: string; message: string }[]> = {};
              for (const w of result.warnings!) {
                if (!w || !w.message || !w.message.trim()) continue; // nothing worth showing
                if (!groups[w.kind]) groups[w.kind] = [];
                groups[w.kind].push(w);
              }
              if (Object.keys(groups).length === 0) return null;
              const KIND_INFO: Record<string, { title: (n: number) => string; tip?: string }> = {
                truncated: {
                  title: (n) => `Some questions were cut off (${n} ${n === 1 ? "request" : "requests"} hit the output limit)`,
                  tip: "Raise Max output tokens, or switch to a model with a larger output ceiling such as gpt-4.1.",
                },
                missing_options: {
                  title: (n) => `${n} question${n === 1 ? "" : "s"} came back with no options`,
                  tip: "The model didn't fill in options for every row. Re-run this chapter, or review these rows before exporting.",
                },
                request_failed: {
                  title: (n) => `${n} ${n === 1 ? "request" : "requests"} failed`,
                  tip: "Part of this chapter is missing from the output — re-run the chapter, or a smaller portion of it.",
                },
                target_shortfall: {
                  title: () => "The PDF contained fewer than the 150-question target",
                  tip: "Retry with a higher-output model or token limit if some page sections did not complete their quota.",
                },
              };
              return Object.entries(groups).map(([kind, items]) => {
                const info = KIND_INFO[kind] ?? { title: (n: number) => `${n} warning${n === 1 ? "" : "s"}` };
                return (
                  <div key={kind} className="rounded-lg border border-amber-300 bg-amber-50 px-4 py-3 text-sm text-amber-900 dark:border-amber-900 dark:bg-amber-950/40 dark:text-amber-300">
                    <p className="font-semibold">{info.title(items.length)}</p>
                    <ul className="mt-1 list-disc pl-5 text-xs">
                      {items.map((w, i) => <li key={i}>{w.message}</li>)}
                    </ul>
                    {info.tip && <p className="mt-2 text-xs">{info.tip}</p>}
                  </div>
                );
              });
            })()}

            <div className="flex items-center justify-between">
              <p className="text-sm">
                <strong>{result.count}</strong> questions extracted
                {result.pdf_source_type && (
                  <span className="ml-2 text-muted">
                    ({result.pdf_source_type === "lba" ? "LBA / Q&A copy" : "Textbook maximum"})
                  </span>
                )}
                {typeof result.chapters === "number" && result.chapters > 0 && (
                  <span className="text-muted">
                    {" "}from {result.chapters} {result.chapters === 1 ? "chapter" : "chapters"}
                    {typeof result.requests === "number" && ` · ${result.requests} requests`}
                    {result.tokens && ` · ${result.tokens.total.toLocaleString()} tokens`}
                  </span>
                )}
              </p>
              <div className="flex gap-2">
                {(["table", "raw"] as const).map((v) => (
                  <button key={v} onClick={() => setView(v)}
                    className={`rounded px-3 py-1 text-xs font-medium ${view === v ? "bg-brand text-white" : "border border-border text-muted"}`}>
                    {v === "table" ? "Table" : "Raw TSV"}
                  </button>
                ))}
              </div>
            </div>

            {view === "table" ? (
              <>
                {result.diagrams && result.diagrams.length > 0 ? (
                  <div className="mb-4 rounded-xl border border-border bg-card p-4">
                    <p className="mb-2 text-xs font-semibold uppercase text-muted">Figures from this PDF</p>
                    <div className="flex flex-wrap gap-3">
                      {result.diagrams.map((img) => (
                        <a key={img.filename} href={img.url} target="_blank" rel="noreferrer" className="block">
                          <img
                            src={img.url}
                            alt={img.filename}
                            className="max-h-40 max-w-[12rem] rounded border border-border bg-white object-contain"
                          />
                          <span className="mt-1 block max-w-[12rem] truncate text-[11px] text-muted">{img.filename}</span>
                        </a>
                      ))}
                    </div>
                  </div>
                ) : null}
                <TsvTable columns={result.columns} rows={result.rows} />
              </>
            ) : (
              <pre className="table-scroll max-h-[70vh] overflow-auto rounded-xl border border-border bg-card p-4 text-xs">{result.tsv}</pre>
            )}
          </>
        )}

        {uploadMode === "single" && !result && !loading && (
          <p className="text-sm text-muted">Upload a <strong>textbook chapter</strong> or a separate <strong>LBA / Q&amp;A booklet</strong>. Set <strong>PDF type</strong> so the extractor knows whether to generate from the full chapter or copy only the printed question paper. Set <strong>Textbook medium</strong> to Kannada or English.</p>
        )}
      </main>
      </div>
    </div>
  );
}

/* ============================================================= */
/* Batch mode — many PDFs, processed one after another            */
/* ============================================================= */

const STATUS_BADGE: Record<BatchFile["status"], string> = {
  pending: "border-border text-muted",
  running: "border-brand text-brand",
  done: "border-emerald-300 text-emerald-700 dark:border-emerald-800 dark:text-emerald-400",
  error: "border-red-300 text-red-700 dark:border-red-800 dark:text-red-400",
};

const STATUS_LABEL: Record<BatchFile["status"], string> = {
  pending: "Pending", running: "Extracting…", done: "Done", error: "Failed",
};

function BatchPanel({
  batchFiles, batchRunning, subjectSheets, currentSubject, viewingId,
  onAddFiles, onRemoveFile, onChapterChange, onRun, onStop, onClearFiles,
  onToggleView, onDownloadFile, onDownloadCombined, onClearCombined,
}: {
  batchFiles: BatchFile[];
  batchRunning: boolean;
  subjectSheets: Record<string, SubjectEntry[]>;
  currentSubject: string;
  viewingId: string | null;
  onAddFiles: (files: FileList | File[]) => void;
  onRemoveFile: (id: string) => void;
  onChapterChange: (id: string, value: string) => void;
  onRun: () => void;
  onStop: () => void;
  onClearFiles: () => void;
  onToggleView: (id: string) => void;
  onDownloadFile: (bf: BatchFile) => void;
  onDownloadCombined: () => void;
  onClearCombined: () => void;
}) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [drag, setDrag] = useState(false);
  const doneCount = batchFiles.filter((f) => f.status === "done").length;
  const errorCount = batchFiles.filter((f) => f.status === "error").length;
  const runnableCount = batchFiles.filter((f) => f.status !== "done" && !!f.file).length;
  const total = batchFiles.length;
  const runningAt = batchFiles.findIndex((f) => f.status === "running");
  const finished = doneCount + errorCount;
  const current = runningAt >= 0
    ? runningAt + 1
    : Math.min(finished + 1, Math.max(total, 1));
  const extractLabel = batchRunning
    ? (total > 0 ? `Extracting ${current}/${total}` : "Extracting…")
    : `🔎 Extract all (${total})`;

  return (
    <div className="space-y-5">
      <div
        onDragOver={(e) => { e.preventDefault(); if (!batchRunning) setDrag(true); }}
        onDragLeave={() => setDrag(false)}
        onDrop={(e) => { e.preventDefault(); setDrag(false); if (!batchRunning && e.dataTransfer.files?.length) onAddFiles(e.dataTransfer.files); }}
        onClick={() => { if (!batchRunning) inputRef.current?.click(); }}
        className={`rounded-xl border-2 border-dashed p-8 text-center transition ${
          batchRunning ? "cursor-not-allowed opacity-60" : "cursor-pointer"
        } ${drag ? "border-brand bg-brand/5" : "border-border bg-card"}`}
      >
        <input
          ref={inputRef} type="file" accept="application/pdf" multiple hidden
          onChange={(e) => { if (e.target.files?.length) onAddFiles(e.target.files); e.target.value = ""; }}
        />
        <p className="text-sm font-medium">Drop chapter PDFs here, or click to browse — select as many as you like</p>
        <p className="mt-1 text-xs text-muted">
          All files share the subject &amp; settings on the left; each keeps its own chapter name, editable below.
        </p>
      </div>

      <div className="flex flex-wrap items-center gap-3">
        <button
          onClick={onRun} disabled={batchRunning || runnableCount === 0}
          className="rounded-lg bg-brand px-5 py-2.5 text-sm font-semibold text-white shadow-sm transition hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-50"
        >
          {extractLabel}
        </button>
        {batchRunning && (
          <button onClick={onStop} className="rounded-lg border border-red-300 bg-card px-4 py-2.5 text-sm font-medium text-red-600 shadow-sm transition hover:border-red-400">
            Stop after current file
          </button>
        )}
        {!batchRunning && batchFiles.length > 0 && (
          <button onClick={onClearFiles} className="rounded-lg border border-border bg-card px-4 py-2.5 text-sm font-medium text-muted shadow-sm transition hover:border-red-400 hover:text-red-500">
            Clear file list
          </button>
        )}
        {(doneCount > 0 || errorCount > 0) && (
          <span className="text-xs text-muted">
            {doneCount} done{errorCount > 0 && `, ${errorCount} failed`}
          </span>
        )}
      </div>

      {batchFiles.length > 0 && !batchRunning && (
        <p className="text-xs text-muted">
          Each chapter is extracted one at a time. Completed results are saved in this browser —
          click <strong>View</strong> to review them or <strong>Download</strong> when ready.
        </p>
      )}

      {batchFiles.length > 0 && (
        <div className="table-scroll max-h-[50vh] overflow-auto rounded-xl border border-border bg-card">
          <table className="w-full text-left text-sm">
            <thead className="sticky top-0 border-b border-border bg-card text-xs uppercase text-muted">
              <tr>
                <th className="px-3 py-2 font-medium">#</th>
                <th className="px-3 py-2 font-medium">File</th>
                <th className="px-3 py-2 font-medium">Chapter name</th>
                <th className="px-3 py-2 font-medium">Status</th>
                <th className="px-3 py-2 font-medium"></th>
              </tr>
            </thead>
            <tbody>
              {batchFiles.map((bf, i) => (
                <Fragment key={bf.id}>
                  <tr className="border-b border-border/60 align-top last:border-0">
                    <td className="px-3 py-2 text-xs text-muted">{i + 1}</td>
                    <td className="max-w-[14rem] px-3 py-2">
                      <div className="truncate text-xs" title={bf.sourceName}>{bf.sourceName}</div>
                      <div className="text-[10px] text-muted">{(bf.sourceSize / 1024).toFixed(0)} KB</div>
                    </td>
                    <td className="px-3 py-2">
                      <input
                        className="input"
                        value={bf.chapter}
                        onChange={(e) => onChapterChange(bf.id, e.target.value)}
                        disabled={bf.status === "running" || bf.status === "done"}
                      />
                    </td>
                    <td className="px-3 py-2">
                      <span className={`rounded border px-2 py-0.5 text-xs font-medium ${STATUS_BADGE[bf.status]}`}>
                        {STATUS_LABEL[bf.status]}
                      </span>
                      {bf.status === "done" && (
                        <div className="mt-1 text-[10px] text-muted">
                          {bf.count} question{bf.count === 1 ? "" : "s"}
                          {!!bf.warnings && ` · ${bf.warnings} warning${bf.warnings === 1 ? "" : "s"}`}
                        </div>
                      )}
                      {bf.status === "error" && bf.errorMsg && (
                        <div className="mt-1 max-w-[16rem] text-[10px] text-red-600 dark:text-red-400">{bf.errorMsg}</div>
                      )}
                    </td>
                    <td className="whitespace-nowrap px-3 py-2 text-right">
                      {bf.status === "done" && (
                        <>
                          <button
                            onClick={() => onToggleView(bf.id)}
                            className="mr-3 text-xs font-medium text-brand hover:opacity-80"
                          >
                            {viewingId === bf.id ? "Hide" : "View"}
                          </button>
                          <button
                            type="button"
                            onClick={() => onDownloadFile(bf)}
                            className="mr-3 text-xs font-medium text-brand hover:opacity-80"
                          >
                            Download
                          </button>
                          {bf.warningDetails && bf.warningDetails.length > 0 && (
                            <button
                              onClick={() => onToggleView(bf.id)}
                              className="mr-3 text-xs font-medium text-amber-600 hover:opacity-80 dark:text-amber-400"
                            >
                              ⚠ Warnings
                            </button>
                          )}
                        </>
                      )}
                      <button
                        onClick={() => onRemoveFile(bf.id)}
                        disabled={bf.status === "running"}
                        className="text-xs text-muted hover:text-red-500 disabled:cursor-not-allowed disabled:opacity-40"
                      >
                        ✕
                      </button>
                    </td>
                  </tr>
                  {viewingId === bf.id && bf.status === "done" && (
                    <tr className="border-b border-border/60">
                      <td colSpan={5} className="bg-background px-3 py-3">
                        <div className="mb-2 flex items-center justify-between">
                          <p className="text-xs text-muted">
                            <strong>{bf.chapter}</strong> — {bf.count} question{bf.count === 1 ? "" : "s"}
                          </p>
                          <button
                            type="button"
                            onClick={() => onDownloadFile(bf)}
                            className="rounded-lg bg-brand px-3 py-1.5 text-xs font-semibold text-white shadow-sm transition hover:opacity-90"
                          >
                            ⬇️ Download this chapter (.xlsx)
                          </button>
                        </div>
                        {bf.warningDetails && bf.warningDetails.length > 0 && (
                          <div className="mb-3 rounded-lg border border-amber-300 bg-amber-50 px-4 py-3 text-sm dark:border-amber-900 dark:bg-amber-950/40">
                            <p className="font-semibold text-amber-900 dark:text-amber-300">
                              ⚠ {bf.warningDetails.length} Warning{bf.warningDetails.length === 1 ? "" : "s"}
                            </p>
                            <ul className="mt-2 list-disc pl-5 text-xs text-amber-800 dark:text-amber-300">
                              {bf.warningDetails.map((w, i) => (
                                <li key={i} className="mb-1">
                                  <span className="font-medium">[{w.kind}]</span> {w.message}
                                </li>
                              ))}
                            </ul>
                          </div>
                        )}
                        <TsvTable columns={bf.columns ?? []} rows={bf.rows ?? []} />
                      </td>
                    </tr>
                  )}
                </Fragment>
              ))}
            </tbody>
          </table>
        </div>
      )}

      <CombinedSheetsPanel
        subjectSheets={subjectSheets}
        currentSubject={currentSubject}
        onDownload={onDownloadCombined}
        onClear={onClearCombined}
      />

      {batchFiles.length === 0 && (
        <p className="text-sm text-muted">
          Drop every chapter PDF for one subject above — they&apos;ll run one at a time (never mixed together), then combine into one sheet for that subject on export.
        </p>
      )}
    </div>
  );
}

/** Everything accumulated so far this session, one export sheet per subject —
 *  built up across separate batch runs (e.g. run the Physics batch, switch
 *  subject, run the Chemistry batch) into a single combined workbook. */
function CombinedSheetsPanel({
  subjectSheets, currentSubject, onDownload, onClear,
}: {
  subjectSheets: Record<string, SubjectEntry[]>;
  currentSubject: string;
  onDownload: () => void;
  onClear: () => void;
}) {
  const subjects = Object.keys(subjectSheets);
  if (subjects.length === 0) return null;

  return (
    <div className="rounded-xl border border-border bg-card p-4">
      <div className="flex items-center justify-between">
        <h3 className="text-sm font-semibold">Combined workbook so far</h3>
        <div className="flex gap-2">
          <button type="button" onClick={onDownload} className="rounded-lg bg-brand px-4 py-1.5 text-xs font-semibold text-white shadow-sm transition hover:opacity-90">
            ⬇️ Download combined Excel
          </button>
          <button onClick={onClear} className="rounded-lg border border-border px-3 py-1.5 text-xs font-medium text-muted transition hover:border-red-400 hover:text-red-500">
            Clear
          </button>
        </div>
      </div>
      <ul className="mt-3 space-y-1 text-xs">
        {subjects.map((subj) => {
          const entries = subjectSheets[subj];
          const rows = entries.reduce((sum, e) => sum + e.rows, 0);
          return (
            <li key={subj} className="flex items-center justify-between rounded border border-border/60 px-3 py-1.5">
              <span>
                <strong>{subj}</strong>{subj === currentSubject && <span className="ml-1 text-muted">(current)</span>}
                <span className="text-muted"> — {entries.length} chapter{entries.length === 1 ? "" : "s"}, {rows} question{rows === 1 ? "" : "s"}</span>
              </span>
            </li>
          );
        })}
      </ul>
      <p className="mt-2 text-[11px] text-muted">
        One sheet per subject in the download, chapters in the order you ran them. Re-running a subject&apos;s batch replaces its sheet here.
      </p>
    </div>
  );
}

/** Fixed top-right stack of per-file completion/failure notices — each one
 *  auto-dismisses (see pushNotice) but can also be closed by hand. */
function Toasts({ items, onDismiss }: { items: Notice[]; onDismiss: (id: string) => void }) {
  if (items.length === 0) return null;
  return (
    <div className="fixed right-4 top-4 z-50 flex w-full max-w-sm flex-col gap-2">
      {items.map((n) => (
        <div
          key={n.id}
          className={`rounded-lg border px-4 py-3 text-sm shadow-lg ${
            n.kind === "success"
              ? "border-emerald-300 bg-emerald-50 text-emerald-900 dark:border-emerald-900 dark:bg-emerald-950 dark:text-emerald-300"
              : "border-red-300 bg-red-50 text-red-900 dark:border-red-900 dark:bg-red-950 dark:text-red-300"
          }`}
        >
          <div className="flex items-start justify-between gap-2">
            <span className="leading-snug">{n.message}</span>
            <button onClick={() => onDismiss(n.id)} className="shrink-0 text-xs opacity-60 hover:opacity-100">✕</button>
          </div>
        </div>
      ))}
    </div>
  );
}

function DiagramCell({ value }: { value: string }) {
  const parts = value.split(/\s+/);
  const urls = parts.filter((part) => /^https?:\/\//i.test(part));
  const rest = parts.filter((part) => !/^https?:\/\//i.test(part)).join(" ").trim();
  if (urls.length === 0) {
    return <div className="whitespace-pre-wrap break-words">{value}</div>;
  }
  return (
    <div className="space-y-2">
      {urls.map((url) => (
        <div key={url} className="space-y-1">
          <img src={url} alt="Answer diagram" className="max-h-48 max-w-xs rounded border border-border bg-white object-contain" />
          <a href={url} target="_blank" rel="noreferrer" className="block break-all text-xs text-brand hover:underline">{url}</a>
        </div>
      ))}
      {rest ? <div className="whitespace-pre-wrap break-words">{rest}</div> : null}
    </div>
  );
}

function TsvTable({ columns, rows }: { columns: string[]; rows: Record<string, string>[] }) {
  if (rows.length === 0) return <p className="text-sm text-muted">No rows.</p>;
  return (
    <div className="table-scroll max-h-[70vh] overflow-auto rounded-xl border border-border bg-card">
      <table className="w-full text-left text-sm">
        <thead className="sticky top-0 border-b border-border bg-card text-xs uppercase text-muted">
          <tr>{columns.map((c) => <th key={c} className="whitespace-nowrap px-3 py-2 font-medium">{c}</th>)}</tr>
        </thead>
        <tbody>
          {rows.map((row, i) => (
            <tr key={i} className="border-b border-border/60 align-top last:border-0">
              {columns.map((c) => (
                <td key={c} className={`px-3 py-2 ${c === "question_text_en" ? "min-w-[28rem] max-w-2xl" : "max-w-xs"}`}>
                  {(c === "diagram_url" || c === "correct_answer" || c === "two_to_five_correct_answer")
                    && /https?:\/\//i.test(row[c] || "") ? (
                    <DiagramCell value={row[c]} />
                  ) : (
                    <div className="whitespace-pre-wrap break-words">{row[c] ?? ""}</div>
                  )}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}


/* ============================================================= */
/* Shared bits                                                    */
/* ============================================================= */

function Dropzone({ file, setFile, inputRef }: {
  file: File | null; setFile: (f: File | null) => void; inputRef: React.RefObject<HTMLInputElement | null>;
}) {
  const [drag, setDrag] = useState(false);
  return (
    <div
      onDragOver={(e) => { e.preventDefault(); setDrag(true); }}
      onDragLeave={() => setDrag(false)}
      onDrop={(e) => { e.preventDefault(); setDrag(false); const f = e.dataTransfer.files?.[0]; if (f?.name.toLowerCase().endsWith(".pdf")) setFile(f); }}
      onClick={() => inputRef.current?.click()}
      className={`cursor-pointer rounded-xl border-2 border-dashed p-8 text-center transition ${drag ? "border-brand bg-brand/5" : "border-border bg-card"}`}
    >
      <input ref={inputRef} type="file" accept="application/pdf" hidden onChange={(e) => { const f = e.target.files?.[0]; if (f) setFile(f); }} />
      {file ? (
        <p className="text-sm font-medium">📄 {file.name} <span className="text-muted">({(file.size / 1024).toFixed(0)} KB)</span></p>
      ) : (
        <>
          <p className="text-sm font-medium">Drop a PDF here, or click to browse</p>
          <p className="mt-1 text-xs text-muted">Questions &amp; answers PDF, or a textbook chapter (exercises at the end + answer key). Every language in the file is extracted.</p>
        </>
      )}
    </div>
  );
}

function Field({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <label className="block">
      <span className="mb-1 block text-xs font-medium text-muted">{label}</span>
      {children}
    </label>
  );
}


async function readError(res: Response): Promise<string> {
  if (res.status === 401) {
    return "Access denied — check the access password in the sidebar.";
  }
  // Prefer FastAPI's { detail } message; fall back to raw text.
  try {
    const data = await res.clone().json();
    if (data?.detail) return typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail);
  } catch {
    /* not JSON */
  }
  return `${res.status}: ${await res.text()}`;
}

function triggerDownload(blob: Blob, filename: string) {
  if (!blob || blob.size === 0) {
    throw new Error("The download was empty. Try again.");
  }
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename || "questions.xlsx";
  a.rel = "noopener";
  a.style.display = "none";
  document.body.appendChild(a);
  a.click();
  // Chrome reads the blob asynchronously; revoking immediately cancels the save.
  window.setTimeout(() => {
    a.remove();
    URL.revokeObjectURL(url);
  }, 4000);
}
