import { useEffect, useRef, useState, type FormEvent } from "react";
import {
  ArrowUp,
  ArrowUpRight,
  BookOpen,
  Check,
  ChevronDown,
  Copy,
  GraduationCap,
  History,
  House,
  Info,
  Leaf,
  Menu,
  MessageSquare,
  Plus,
  RefreshCw,
  ShieldCheck,
  Sparkles,
  ThumbsDown,
  ThumbsUp,
  Trash2,
  Wallet,
  X,
} from "lucide-react";

type Claim = { text: string; citations: string[] };
type Source = {
  id: string;
  title: string;
  url: string;
  sections: string[];
  pages: number[];
  excerpt: string;
  office: string;
  effective_date: string | null;
  updated_date: string | null;
  reviewed_date: string | null;
  retrieved_at: string | null;
};
type Reply = {
  id: string;
  decision: string;
  answer: string;
  direct_answer: Claim[];
  explanation: Claim[];
  next_steps: Claim[];
  sources: Source[];
  contact: { name: string; url: string } | null;
  limited_notice: string | null;
  mode: string;
};
type Turn = {
  id: string;
  question: string;
  reply?: Reply;
  feedback?: "yes" | "no";
};
type Conversation = { id: string; title: string; turns: Turn[] };
type Health = {
  status: string;
  model: string;
  mode: string;
  message: string;
  corpus_notice: string;
  privacy_notice: string;
};
const STORE = "policyqa-conversations-v1";
const PREF = "policyqa-save-history";
const categories = [
  {
    name: "Academic policies",
    icon: BookOpen,
    questions: [
      "What does the academic credit hour policy require?",
      "What is the academic integrity policy?",
      "How do I withdraw from a course?",
    ],
  },
  {
    name: "Housing & residence",
    icon: House,
    questions: [
      "How do I request a housing exception?",
      "Can I have an emotional support animal in university housing?",
      "What are the rules for open flames on campus?",
    ],
  },
  {
    name: "Registration & graduation",
    icon: GraduationCap,
    questions: [
      "What are the requirements for graduation?",
      "How do accelerated bachelor’s-to-master’s pathways work?",
      "Where can I find registration deadlines?",
    ],
  },
  {
    name: "Financial aid",
    icon: Wallet,
    questions: [
      "Where can I find scholarship renewal requirements?",
      "How does withdrawing affect my financial aid?",
      "What aid is available for student employees?",
    ],
  },
  {
    name: "IT & student employment",
    icon: ShieldCheck,
    questions: [
      "I'm on the faculty. Can I share my W&M password with a colleague?",
      "Can I use university email for political campaigning?",
      "What are the rules for student employment?",
    ],
  },
  {
    name: "Campus life & safety",
    icon: Leaf,
    questions: [
      "Is smoking allowed near building entrances?",
      "What are the rules for posting signs on campus?",
      "What does the student conduct policy cover?",
    ],
  },
];
const initialQuestions = [
  "I'm on the faculty. Can I share my W&M password with a colleague?",
  "Is smoking allowed near building entrances?",
  "What does the academic credit hour policy require?",
];
const newConversation = (): Conversation => ({
  id: crypto.randomUUID(),
  title: "New conversation",
  turns: [],
});
function savedConversations(): Conversation[] {
  try {
    if (localStorage.getItem(PREF) !== "true") return [];
    const value: unknown = JSON.parse(localStorage.getItem(STORE) || "[]");
    // Stored state is untrusted and bounded; discard damaged/older schemas.
    if (!Array.isArray(value) || value.length > 20) return [];
    return value.filter(
      (c): c is Conversation =>
        c &&
        typeof c.id === "string" &&
        typeof c.title === "string" &&
        Array.isArray(c.turns) &&
        c.turns.length <= 60 &&
        c.turns.every(
          (t: Turn) =>
            typeof t.id === "string" &&
            typeof t.question === "string" &&
            (!t.reply ||
              (typeof t.reply.answer === "string" &&
                Array.isArray(t.reply.sources) &&
                ["direct_answer", "explanation", "next_steps"].every((k) =>
                  Array.isArray(t.reply?.[k as keyof Reply]),
                ))),
        ),
    );
  } catch {
    return [];
  }
}
function safeLink(url: string): string | undefined {
  try {
    const u = new URL(url);
    return u.protocol === "https:" &&
      (u.hostname === "wm.edu" ||
        u.hostname.endsWith(".wm.edu") ||
        u.hostname === "www.dhrm.virginia.gov")
      ? u.href
      : undefined;
  } catch {
    return undefined;
  }
}
function readable(reply: Reply) {
  return (
    [
      ["Direct answer", reply.direct_answer],
      ["Relevant policy explanation", reply.explanation],
      ["Recommended next steps", reply.next_steps],
    ]
      .map(
        ([title, claims]) =>
          `${title}\n${(claims as Claim[]).map((c) => `${c.text} ${c.citations.map((s) => `[${s}]`).join("")}`).join("\n")}`,
      )
      .join("\n\n") +
    "\n\nOfficial sources\n" +
    reply.sources
      .map(
        (s) => `[${s.id}] ${s.title}: ${safeLink(s.url) || "Link unavailable"}`,
      )
      .join("\n") +
    "\n\nAI-powered informational tool; not an official university decision."
  );
}

export default function App() {
  const [conversations, setConversations] = useState<Conversation[]>(() => {
    const saved = savedConversations();
    return saved.length ? saved : [newConversation()];
  });
  const [activeId, setActiveId] = useState<string | null>(null);
  const active =
    conversations.find((c) => c.id === activeId) || conversations[0];
  const [sidebar, setSidebar] = useState(() => window.innerWidth >= 1000);
  const [category, setCategory] = useState<number | null>(null);
  const [question, setQuestion] = useState("");
  const [pending, setPending] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [health, setHealth] = useState<Health | null>(null);
  const [saveHistory, setSaveHistory] = useState(() => {
    try {
      return localStorage.getItem(PREF) === "true";
    } catch {
      return false;
    }
  });
  const [copied, setCopied] = useState("");
  const input = useRef<HTMLTextAreaElement>(null);
  const bottom = useRef<HTMLDivElement>(null);
  const controller = useRef<AbortController | null>(null);
  const setup = useRef<HTMLDialogElement>(null);
  const privacy = useRef<HTMLDialogElement>(null);
  const deleteDialog = useRef<HTMLDialogElement>(null);
  const status = health?.status === "ready";
  const questions =
    category === null ? initialQuestions : categories[category].questions;

  async function checkHealth() {
    try {
      const r = await fetch("/api/health", {
        signal: AbortSignal.timeout(6000),
      });
      if (!r.ok) throw new Error();
      setHealth(await r.json());
    } catch {
      setHealth({
        status: "offline",
        model: "",
        mode: "",
        message:
          "The assistant server is unavailable. Start the app and try again.",
        corpus_notice:
          "The corpus is a frozen research snapshot, not a live view of university policy.",
        privacy_notice: "",
      });
    }
  }
  useEffect(() => {
    void checkHealth();
    return () => controller.current?.abort();
  }, []);
  useEffect(() => {
    try {
      localStorage.setItem(PREF, String(saveHistory));
      if (saveHistory)
        localStorage.setItem(STORE, JSON.stringify(conversations));
      else localStorage.removeItem(STORE);
    } catch {
      setNotice(
        "Browser storage is unavailable or full. This conversation will only stay open in this tab.",
      );
    }
  }, [conversations, saveHistory]);
  useEffect(() => {
    bottom.current?.scrollIntoView({ behavior: "instant", block: "end" });
  }, [active?.turns.length, pending]);
  useEffect(() => {
    const escape = (e: KeyboardEvent) => {
      if (e.key === "Escape" && window.innerWidth < 1000) setSidebar(false);
    };
    window.addEventListener("keydown", escape);
    return () => window.removeEventListener("keydown", escape);
  }, []);

  function choose(text: string) {
    setQuestion(text);
    input.current?.focus();
  }
  function startNew() {
    if (pending) return;
    const next = newConversation();
    setConversations((cs) =>
      [next, ...cs.filter((c) => c.turns.length)].slice(0, 20),
    );
    setActiveId(next.id);
    setQuestion("");
    setError("");
    setCategory(null);
    if (window.innerWidth < 1000) setSidebar(false);
    input.current?.focus();
  }
  async function submit(e?: FormEvent) {
    e?.preventDefault();
    if (!question.trim() || pending) return;
    const text = question.trim(),
      conversationId = active.id,
      turnId = crypto.randomUUID();
    const history = active.turns
      .filter((t) => t.reply && t.reply.mode !== "mock")
      .slice(-3)
      .map((t) => ({
        question: t.question,
        answer: t.reply!.answer.slice(0, 6000),
      }));
    setPending(true);
    setError("");
    setQuestion("");
    setConversations((cs) =>
      cs.map((c) =>
        c.id === conversationId
          ? {
              ...c,
              title: c.turns.length ? c.title : text.slice(0, 65),
              turns: [...c.turns, { id: turnId, question: text }].slice(-60),
            }
          : c,
      ),
    );
    const abort = new AbortController();
    controller.current = abort;
    const timeout = setTimeout(() => abort.abort(), 600000);
    try {
      const r = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: text, history }),
        signal: abort.signal,
      });
      if (!r.ok) {
        const body = await r.json().catch(() => ({}));
        throw new Error(
          typeof body.detail === "string"
            ? body.detail
            : "The question could not be processed. Please try again.",
        );
      }
      const reply: Reply = await r.json();
      setConversations((cs) =>
        cs.map((c) =>
          c.id === conversationId
            ? {
                ...c,
                turns: c.turns.map((t) =>
                  t.id === turnId ? { ...t, reply } : t,
                ),
              }
            : c,
        ),
      );
    } catch (err) {
      setError(
        abort.signal.aborted
          ? "Stopped waiting. The server may still be finishing this answer; wait a moment before retrying."
          : err instanceof Error
            ? err.message
            : "Connection interrupted. Please try again.",
      );
      setQuestion(text);
      setConversations((cs) =>
        cs.map((c) =>
          c.id === conversationId
            ? { ...c, turns: c.turns.filter((t) => t.id !== turnId) }
            : c,
        ),
      );
    } finally {
      clearTimeout(timeout);
      controller.current = null;
      setPending(false);
      input.current?.focus();
    }
  }
  async function copy(reply: Reply) {
    try {
      await navigator.clipboard.writeText(readable(reply));
      setCopied(reply.id);
      setTimeout(() => setCopied(""), 2500);
    } catch {
      setNotice(
        "Copy is unavailable in this browser. Select the response text to copy it manually.",
      );
    }
  }
  function feedback(turnId: string, value: "yes" | "no") {
    setConversations((cs) =>
      cs.map((c) =>
        c.id === active.id
          ? {
              ...c,
              turns: c.turns.map((t) =>
                t.id === turnId
                  ? { ...t, feedback: t.feedback === value ? undefined : value }
                  : t,
              ),
            }
          : c,
      ),
    );
    setNotice(
      "Feedback noted in this conversation only. It is not sent to the project team.",
    );
  }
  function claims(items: Claim[], reply: Reply) {
    return items.map((c, i) => (
      <p key={i}>
        {c.text}{" "}
        {c.citations
          .filter((id) => reply.sources.some((s) => s.id === id))
          .map((id) => (
            <a
              className="citation"
              key={id}
              href={`#source-${reply.id}-${id}`}
              onClick={() => {
                const el = document.getElementById(`source-${reply.id}-${id}`);
                if (el instanceof HTMLDetailsElement) el.open = true;
              }}
              aria-label={`Read source ${id}`}
            >
              {id}
            </a>
          ))}
      </p>
    ));
  }

  return (
    <div className={`app ${sidebar ? "with-sidebar" : ""}`}>
      <a className="skip-link" href="#main">
        Skip to conversation
      </a>
      <aside
        id="sidebar"
        className={`sidebar ${sidebar ? "is-open" : ""}`}
        aria-label="Conversation navigation"
        hidden={!sidebar}
      >
        <a className="brand" href="#main">
          <span className="brand-mark">
            <GraduationCap size={25} />
          </span>
          <span>
            W&M<span className="brand-sub">POLICY ASSISTANT</span>
          </span>
        </a>
        <button className="new-chat" onClick={startNew} disabled={pending}>
          <Plus size={18} /> New conversation
        </button>
        <div className="sidebar-label">
          <History size={14} /> YOUR CONVERSATIONS
        </div>
        <nav className="conversation-list" aria-label="Conversation history">
          {conversations.map((c) => (
            <button
              key={c.id}
              disabled={pending}
              className={c.id === active.id ? "selected" : ""}
              aria-current={c.id === active.id ? "page" : undefined}
              onClick={() => {
                setActiveId(c.id);
                setError("");
                setQuestion("");
                if (window.innerWidth < 1000) setSidebar(false);
              }}
            >
              <MessageSquare size={16} />
              <span>{c.title}</span>
            </button>
          ))}
        </nav>
        <div className="sidebar-note">
          <BookOpen size={20} />
          <strong>Grounded in university sources.</strong>
          <p>Clear explanations. Linked policies. Space for your questions.</p>
          <a
            href="https://www.wm.edu/offices/ce/policies/"
            target="_blank"
            rel="noreferrer"
          >
            Explore the Policy Library <ArrowUpRight size={14} />
          </a>
        </div>
        <div className="sidebar-bottom">
          <label className="save-toggle">
            <input
              type="checkbox"
              checked={saveHistory}
              onChange={(e) => setSaveHistory(e.target.checked)}
            />{" "}
            Save history on this device
          </label>
          <p>
            {saveHistory
              ? "Saved in this browser until you clear it."
              : "History stays in this tab until you leave."}
          </p>
          <button
            className="subtle-button"
            onClick={() => deleteDialog.current?.showModal()}
            disabled={pending}
          >
            <Trash2 size={14} /> Clear all conversations
          </button>
          <button
            className="subtle-button"
            onClick={() => privacy.current?.showModal()}
          >
            <ShieldCheck size={14} /> Privacy & about this tool
          </button>
        </div>
      </aside>
      <div className="workspace">
        <header className="topbar">
          <div>
            <button
              className="icon-button"
              aria-label={
                sidebar
                  ? "Hide conversation sidebar"
                  : "Show conversation sidebar"
              }
              aria-expanded={sidebar}
              aria-controls="sidebar"
              onClick={() => setSidebar(!sidebar)}
            >
              <Menu size={20} />
            </button>
            <span className="topbar-title">W&M Policy Assistant</span>
            <span className="project-tag">STUDENT PROJECT</span>
          </div>
          <button
            className="connection"
            onClick={() => {
              void checkHealth();
              if (!status) setup.current?.showModal();
            }}
          >
            <span className={`status-dot ${status ? "online" : ""}`} />
            {health === null
              ? "Connecting"
              : status
                ? health.mode === "mock"
                  ? "Mock preview"
                  : "Model connected"
                : "Setup needed"}
            <ChevronDown size={13} />
          </button>
        </header>
        <main id="main" tabIndex={-1}>
          {health && !status && (
            <div className="setup-banner" role="status">
              <Info size={18} />
              <span>{health.message}</span>
              <button onClick={() => setup.current?.showModal()}>
                Setup guide <ArrowUpRight size={14} />
              </button>
              <button
                className="icon-button"
                aria-label="Check model connection again"
                onClick={() => void checkHealth()}
              >
                <RefreshCw size={16} />
              </button>
            </div>
          )}
          {health?.mode === "mock" && (
            <div className="setup-banner" role="status">
              Mock preview — responses are simulated and must not be used as
              policy advice.
            </div>
          )}
          {!active.turns.length ? (
            <section className="welcome">
              <div className="eyebrow">
                <span /> YOUR CAMPUS. YOUR QUESTIONS.
              </div>
              <h1>A little clarity goes a long way.</h1>
              <p className="welcome-copy">
                Find your way through William & Mary policies,
                <br className="desktop-break" /> with clear answers and sources
                you can check.
              </p>
              <div className="welcome-features">
                <span>
                  <ShieldCheck size={15} /> Official sources
                </span>
                <span>
                  <MessageSquare size={15} /> Plain-language answers
                </span>
                <span>
                  <BookOpen size={15} /> Cited policy sections
                </span>
              </div>
              <div className="section-heading">
                <h2>What can we help you explore?</h2>
                <span>Choose a topic</span>
              </div>
              <div className="category-grid">
                {categories.map((c, i) => (
                  <button
                    key={c.name}
                    className={`category-card ${category === i ? "active" : ""}`}
                    aria-pressed={category === i}
                    onClick={() => setCategory(category === i ? null : i)}
                  >
                    <c.icon size={23} strokeWidth={1.5} />
                    <span>{c.name}</span>
                    <ArrowUpRight size={16} className="card-arrow" />
                  </button>
                ))}
              </div>
              <div className="section-heading suggested-heading">
                <h2>
                  {category === null
                    ? "Not sure where to start?"
                    : categories[category].name}
                </h2>
                <span>Try a question</span>
              </div>
              <div className="suggestions">
                {questions.map((q) => (
                  <button key={q} onClick={() => choose(q)}>
                    <span>{q}</span>
                    <ArrowUpRight size={16} />
                  </button>
                ))}
              </div>
              <p className="coverage-note">
                <Info size={14} /> Coverage varies by topic. If a policy isn’t
                in the sources, we’ll say so.
              </p>
            </section>
          ) : (
            <section className="thread" aria-label="Conversation">
              {active.turns.map((turn) => (
                <article className="turn" key={turn.id}>
                  <div className="question-row">
                    <span className="avatar user-avatar">You</span>
                    <div>
                      <span className="message-label">YOU</span>
                      <p>{turn.question}</p>
                    </div>
                  </div>
                  {turn.reply && (
                    <div className="answer-row">
                      <span className="avatar assistant-avatar">
                        <GraduationCap size={20} />
                      </span>
                      <div className="answer-content">
                        <div className="message-heading">
                          <span className="message-label">
                            POLICY ASSISTANT
                          </span>
                          <span
                            className={`decision decision-${turn.reply.decision}`}
                          >
                            {(
                              {
                                answer: "Source-grounded answer",
                                limited: "Partial answer",
                                clarify: "A little more context",
                                abstain: "Not enough evidence",
                              } as Record<string, string>
                            )[turn.reply.decision] || turn.reply.decision}
                          </span>
                        </div>
                        <h2>Direct answer</h2>
                        {claims(turn.reply.direct_answer, turn.reply)}
                        {turn.reply.limited_notice && (
                          <p className="answer-note">
                            {turn.reply.limited_notice}
                          </p>
                        )}
                        <h3>Relevant policy explanation</h3>
                        {turn.reply.explanation.length ? (
                          claims(turn.reply.explanation, turn.reply)
                        ) : (
                          <p>
                            {turn.reply.sources.length
                              ? "The cited sections below contain the available policy evidence."
                              : "There isn’t enough verified policy text to provide an explanation yet."}
                          </p>
                        )}
                        <h3>Recommended next steps</h3>
                        {claims(turn.reply.next_steps, turn.reply)}
                        <p className="guidance-label">
                          General guidance is not an official decision.
                        </p>
                        {turn.reply.contact && (
                          <p>
                            Contact:{" "}
                            {safeLink(turn.reply.contact.url) ? (
                              <a
                                href={safeLink(turn.reply.contact.url)}
                                target="_blank"
                                rel="noreferrer"
                              >
                                {turn.reply.contact.name} ↗
                              </a>
                            ) : (
                              turn.reply.contact.name
                            )}
                          </p>
                        )}
                        <div className="sources-heading">
                          <BookOpen size={15} />
                          <h3>Official sources</h3>
                          <span>{turn.reply.sources.length}</span>
                        </div>
                        {turn.reply.sources.length ? (
                          turn.reply.sources.map((s) => (
                            <details
                              className="source-card"
                              key={s.id}
                              id={`source-${turn.reply!.id}-${s.id}`}
                            >
                              <summary>
                                <span className="source-number">{s.id}</span>
                                <span>
                                  {s.title}
                                  <small>
                                    {s.sections.join(" › ")}
                                    {s.pages.length
                                      ? ` · page ${s.pages.join(", ")}`
                                      : ""}
                                  </small>
                                </span>
                                <ChevronDown size={16} />
                              </summary>
                              <div className="source-body">
                                <p>{s.excerpt}</p>
                                <dl>
                                  <dt>Last updated</dt>
                                  <dd>{s.updated_date || "Not stated"}</dd>
                                  <dt>Effective</dt>
                                  <dd>{s.effective_date || "Not stated"}</dd>
                                  <dt>Last reviewed</dt>
                                  <dd>{s.reviewed_date || "Not stated"}</dd>
                                  <dt>Snapshot captured</dt>
                                  <dd>
                                    {s.retrieved_at?.slice(0, 10) ||
                                      "Not stated"}
                                  </dd>
                                </dl>
                                {safeLink(s.url) && (
                                  <a
                                    href={safeLink(s.url)}
                                    target="_blank"
                                    rel="noreferrer"
                                  >
                                    Open official source{" "}
                                    <ArrowUpRight size={14} />
                                  </a>
                                )}
                              </div>
                            </details>
                          ))
                        ) : (
                          <p className="no-sources">
                            No policy section supports an answer yet.{" "}
                            <a
                              href="https://www.wm.edu/offices/ce/policies/"
                              target="_blank"
                              rel="noreferrer"
                            >
                              Browse the official Policy Library ↗
                            </a>
                          </p>
                        )}
                        <div className="answer-actions">
                          <button onClick={() => void copy(turn.reply!)}>
                            {copied === turn.reply.id ? (
                              <Check size={15} />
                            ) : (
                              <Copy size={15} />
                            )}{" "}
                            {copied === turn.reply.id
                              ? "Copied"
                              : "Copy response"}
                          </button>
                          <span />
                          <button
                            aria-label="Helpful answer"
                            aria-pressed={turn.feedback === "yes"}
                            onClick={() => feedback(turn.id, "yes")}
                          >
                            <ThumbsUp size={15} />
                          </button>
                          <button
                            aria-label="Not helpful answer"
                            aria-pressed={turn.feedback === "no"}
                            onClick={() => feedback(turn.id, "no")}
                          >
                            <ThumbsDown size={15} />
                          </button>
                        </div>
                      </div>
                    </div>
                  )}
                </article>
              ))}
              {pending && (
                <div className="loading" role="status">
                  <span className="loading-dot" />
                  <span>
                    Reading policy sections and checking the answer…
                    <small>
                      A local model may need a few minutes on its first run.
                    </small>
                  </span>
                  <button onClick={() => controller.current?.abort()}>
                    Stop waiting
                  </button>
                </div>
              )}
              <div ref={bottom} />
            </section>
          )}
        </main>
        <div className="composer-area">
          {error && (
            <div className="error" role="alert">
              {error}
            </div>
          )}
          {notice && (
            <div className="notice" role="status">
              <span>{notice}</span>
              <button
                aria-label="Dismiss notification"
                onClick={() => setNotice("")}
              >
                <X size={15} />
              </button>
            </div>
          )}
          <form className="composer" onSubmit={(e) => void submit(e)}>
            <label htmlFor="question" className="sr-only">
              Ask a policy question
            </label>
            <textarea
              ref={input}
              id="question"
              placeholder={
                active.turns.length
                  ? "Ask a follow-up question…"
                  : "What would you like to know?"
              }
              rows={2}
              value={question}
              maxLength={2000}
              disabled={pending}
              onChange={(e) => setQuestion(e.target.value)}
              onKeyDown={(e) => {
                if (
                  e.key === "Enter" &&
                  !e.shiftKey &&
                  !e.nativeEvent.isComposing
                ) {
                  e.preventDefault();
                  void submit();
                }
              }}
            />
            <div className="composer-bottom">
              <span>
                <ShieldCheck size={13} /> Please leave out personal or sensitive
                details.
              </span>
              <button
                className="send-button"
                type="submit"
                disabled={pending || !question.trim()}
                aria-label="Send question"
              >
                <ArrowUp size={19} />
              </button>
            </div>
          </form>
          <p className="disclaimer">
            An AI guide, not an official university representative.{" "}
            <button onClick={() => privacy.current?.showModal()}>
              Always verify important decisions.
            </button>
          </p>
        </div>
        <footer>
          <span>
            <Leaf size={12} /> A little guidance for the path ahead.
          </span>
          <span>WILLIAM & MARY · STUDENT RESEARCH PROJECT</span>
        </footer>
      </div>
      <dialog ref={setup} className="info-dialog" aria-labelledby="setup-title">
        <button
          className="dialog-close icon-button"
          aria-label="Close setup guide"
          onClick={() => setup.current?.close()}
        >
          <X />
        </button>
        <span className="dialog-icon">
          <Sparkles />
        </span>
        <h2 id="setup-title">Let’s connect your local model.</h2>
        <p>
          Install Ollama from{" "}
          <a
            href="https://ollama.com/download"
            target="_blank"
            rel="noreferrer"
          >
            ollama.com/download
          </a>
          , open it, then run these commands in your project terminal:
        </p>
        <pre>ollama pull qwen2.5:3b{"\n"}bash scripts/start_local.sh</pre>
        <p>
          Your questions go to the local model through the Python server. You
          don’t need a paid API key. The initial model download is about 1.9 GB.
        </p>
        <p>
          <strong>Server status:</strong> {health?.message || "Checking…"}
        </p>
        <button className="primary-button" onClick={() => void checkHealth()}>
          <RefreshCw size={16} /> Check connection
        </button>
        <p>
          See <code>docs/APP_SETUP.md</code> for Docker and other model servers.
        </p>
      </dialog>
      <dialog
        ref={privacy}
        className="info-dialog"
        aria-labelledby="privacy-title"
      >
        <button
          className="dialog-close icon-button"
          aria-label="Close privacy details"
          onClick={() => privacy.current?.close()}
        >
          <X />
        </button>
        <span className="dialog-icon">
          <ShieldCheck />
        </span>
        <h2 id="privacy-title">Helpful by design. Clear about its limits.</h2>
        <p>
          This student project is not an official university representative and
          cannot approve exceptions or make decisions for you.
        </p>
        <h3>Your conversations</h3>
        <p>
          History is kept in memory for this tab by default. “Save history on
          this device” stores it in this browser; you can erase it anytime.
          Feedback stays with the conversation. The app does not store chat text
          on the server.
        </p>
        <p>
          The latest three turns are sent with follow-ups to your configured
          model server. A remote model provider may have its own retention
          policy. Avoid student IDs, passwords, financial records, or private
          case details.
        </p>
        <h3>About the evidence</h3>
        <p>
          {health?.corpus_notice ||
            "Answers use 48 policy documents captured on December 15, 2026. The collection is limited and may not reflect later changes."}
        </p>
        <p>
          Housing, aid, registration, and other topics may not be covered. The
          assistant should ask for context or acknowledge missing evidence.
          Automated support checks can still make mistakes.
        </p>
      </dialog>
      <dialog
        ref={deleteDialog}
        className="info-dialog"
        aria-labelledby="delete-title"
      >
        <h2 id="delete-title">Clear all conversations?</h2>
        <p>
          This removes conversations and feedback from this app and this
          browser’s saved history.
        </p>
        <div className="dialog-actions">
          <button
            className="subtle-button"
            onClick={() => deleteDialog.current?.close()}
          >
            Keep conversations
          </button>
          <button
            className="primary-button"
            onClick={() => {
              setConversations([newConversation()]);
              setActiveId(null);
              setQuestion("");
              setError("");
              setSaveHistory(false);
              deleteDialog.current?.close();
            }}
          >
            Clear conversations
          </button>
        </div>
      </dialog>
    </div>
  );
}
