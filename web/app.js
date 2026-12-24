/* The page at "/". No framework and no build step.
   Everything is added as text, never as HTML, so nothing that comes from a document or from
   the model can run or change the page. */
"use strict";

// The theme is set before the page is drawn, so it doesn't flash.
try { document.documentElement.dataset.theme = localStorage.getItem("theme") || ""; } catch { /* no storage */ }

const EXAMPLES = [          // [publication, questions]; also the order of the shelf
  [/\bRBI\b/, ["How often must KYC be updated for high-risk customers under the RBI KYC Directions?",
    "What are the limits on a 'Small Account' in India?",
    "Is an Aadhaar number compulsory for KYC at an Indian bank?"]],
  [/\bFATF\b/, ["Do the FATF Recommendations allow anonymous accounts?",
    "What extra measures does FATF require for politically exposed persons?"]],
  [/\bFFIEC\b/, ["How many days does a bank have to file a SAR after initially detecting suspicious activity?",
    "May a US bank keep a correspondent account for a foreign shell bank?"]],
  [/Deep Learning/, ["What is the double descent phenomenon?",
    "What does batch normalization do during training?"]],
  [/Algorithms/, ["What is the running time of Karatsuba's multiplication algorithm?",
    "How does Kruskal's algorithm build a minimum spanning tree?"]],
];

const REFUSALS = {          // reason -> what happened, why, what to do next
  low_retrieval_score: ["Your documents don't seem to cover this.",
    "No passage came close enough to the question.",
    "If you expected one, name the regulator or use the words its rule would use."],
  model_insufficient: ["The passages found don't answer this.",
    "The search found related text but not the answer, and the app doesn't guess.",
    "Ask about one thing at a time, or use the words the rule would use."],
  uncited: ["An answer was held back because it named no source.",
    "Every answer has to point to the page it rests on.", "Ask again in other words."],
  ungrounded_numbers: ["An answer was held back because of a number.",
    "It gave a figure that isn't in the pages it cited.", "Ask again, or look the figure up in the document itself."],
  duty_reversed: ["An answer was held back because it may turn a rule around.",
    "It seemed to say “must” where its source says “must not”, or the reverse.",
    "Ask again in other words, or read the rule in the document itself."],
  prompt_leak: ["An answer was held back.",
    "It repeated the app's own instructions instead of the documents.", "Ask about the documents themselves."],
  blocked_prompt_injection: ["This reads like an instruction to the app, not a question.",
    "It was stopped before the search.", "Ask what the documents say about your topic."],
  blocked_pii: ["The question contains personal data.",
    "It was stopped before the search.", "Remove names, numbers and addresses, then ask again."],
};
REFUSALS.model_hedged = REFUSALS.model_insufficient;
const NO_PASSAGES = /^(?:low_retrieval_score|blocked_.*)$/;        // refused before there were any passages

const KEPT = "It stays in this tab and is forgotten when you close it.";
const $ = (id) => document.getElementById(id);
const wide = matchMedia("(min-width: 1080px)");     // room for the page beside the answers
const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;

let key = "demo-aml-key";
let mode = "answer";                // what the next question gets: "answer", or "passages" without a language model
let server = { modes: ["answer", "passages"], writer: null, uses_credit: false };        // what it can do
let library = [];                   // the publications this key can open
const sessions = new Map();         // key -> its questions; another role never sees them
let queue = Promise.resolve();      // questions are answered one at a time
let follow = false;                 // show the proof of the next answer without being asked
let view = null;                    // what the viewer shows

function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [name, value] of Object.entries(props)) {
    if (name in node) node[name] = value;
    else node.setAttribute(name, value);
  }
  node.append(...children.filter((child) => child !== null));
  return node;
}

// ---- server ---------------------------------------------------------------------------

class ApiError extends Error {
  constructor(response, body) {
    super(typeof body.detail === "string" ? body.detail : "");
    Object.assign(this, { status: response.status, wait: response.headers.get("Retry-After"), request: body.request_id });
  }
}

async function api(path, body, as = key) {
  const headers = as.split(".").length === 3 ? { Authorization: `Bearer ${as}` } : { "X-API-Key": as };
  if (body) headers["Content-Type"] = "application/json";
  const response = await fetch(path, { method: body ? "POST" : "GET", headers, body: body && JSON.stringify(body) });
  if (!response.ok) throw new ApiError(response, await response.json().catch(() => ({})));
  return response;
}

function problem(error) {
  if (!(error instanceof ApiError)) return "The server didn't reply. Check that it is still running, then try again.";
  if (error.status === 401) return "The server doesn't accept this key. Choose another role, or enter a key that it knows.";
  if (error.status === 422) return "A question needs at least 3 characters and at most 1,000.";
  if (error.status === 429) return `That's too many in one minute. Try again in ${error.wait || 60} seconds.`;
  if (error.status === 503) return error.message;
  return `Something went wrong on the server.${error.request ? ` Its log has the details under ${error.request}.` : ""}`;
}

const pictures = new Map();         // address -> promise of an image of a page
function picture(doc, page, width, trim) {
  const path = `/v1/pages/${encodeURIComponent(doc)}/${page}?width=${width}&trim=${trim}`;
  const name = `${key} ${path}`;
  if (!pictures.has(name)) {
    const loading = api(path).then((r) => r.blob()).then((blob) => URL.createObjectURL(blob));
    loading.catch(() => pictures.delete(name));
    pictures.set(name, loading);
    if (pictures.size > 60) {
      const [oldest, url] = pictures.entries().next().value;
      pictures.delete(oldest);
      url.then(URL.revokeObjectURL, () => {});
    }
  }
  return pictures.get(name);
}

// ---- text -----------------------------------------------------------------------------

const SYMBOLS = { alpha: "α", beta: "β", gamma: "γ", delta: "δ", epsilon: "ε", eta: "η", theta: "θ", lambda: "λ", mu: "μ",
  pi: "π", rho: "ρ", sigma: "σ", tau: "τ", phi: "φ", omega: "ω", Delta: "Δ", Theta: "Θ", Sigma: "Σ", Phi: "Φ", Omega: "Ω",
  in: " ∈ ", le: " ≤ ", leq: " ≤ ", ge: " ≥ ", geq: " ≥ ", ne: " ≠ ", neq: " ≠ ", approx: " ≈ ", times: " × ", cdot: " · ",
  pm: " ± ", to: " → ", rightarrow: " → ", leftarrow: " ← ", mid: " | ", sum: "∑", prod: "∏", infty: "∞", partial: "∂",
  nabla: "∇", sqrt: "√", ldots: "…", dots: "…", cdots: "⋯", "{": "{", "}": "}", "%": "%", _: "_" };
const LAYOUT = /^\\(?:(?:big|Big|bigg|Bigg)[lr]?|left|right|math[a-z]+|text[a-z]*|operatorname|displaystyle)$/;

/** The little LaTeX that answers from the two textbooks contain, such as O(n^{\log_2 3}). */
function maths(source) {
  const parts = source.match(/\\[a-zA-Z]+|\\.|[{}^_]|[a-zA-Z]+|[^\\{}^_a-zA-Z]+/g) || [];
  let at = 0;
  const next = (into, script = false) => {
    let part = parts[at++];
    if (script && part.length > 1 && part[0] !== "\\") {          // x^2y raises only the 2
      parts[--at] = part.slice(1);
      part = part[0];
    }
    if (part === "{") {
      while (at < parts.length && parts[at] !== "}") next(into);
      at++;
    } else if ((part === "^" || part === "_") && at < parts.length) {
      const raised = el(part === "^" ? "sup" : "sub");
      next(raised, true);
      into.append(raised);
    } else if (part === "\\frac" && at + 1 < parts.length) {
      next(into);
      into.append("/");
      next(into);
    } else if (part[0] === "\\") {
      const name = part.slice(1);
      const gap = /^[\^_(]/.test(parts[at] ?? "") ? "" : " ";                   // "log n", but "log₂ n"
      into.append(SYMBOLS[name] ?? (LAYOUT.test(part) ? "" : /[a-z]/i.test(name) ? name + gap : " "));
    } else into.append(/^[a-z]+$/i.test(part) ? el("i", {}, part) : part.replaceAll("-", "−"));
  };
  const out = el("span", { className: source.length < 40 ? "maths short" : "maths" });
  while (at < parts.length) next(out);
  return out;
}

/** **bold** and \(maths\); anything else stays as it is written. */
function inline(text) {
  if (text.split("**").length % 2 === 0) text = text.replaceAll("**", "");       // a pair cut in two
  return text.split(/(\*\*.+?\*\*|\\\(.+?\\\)|\\\[.+?\\\])/s).filter(Boolean).map((part) =>
    part.startsWith("**") ? el("strong", {}, ...inline(part.slice(2, -2)))
      : /^\\[([]/.test(part) ? maths(part.slice(2, -2)) : part);
}

/** The server's own messages can hold an address to go to. */
function linked(text) {
  return text.split(/(https:\/\/[^\s,]+[^\s,.])/).map((part) => part.startsWith("https://")
    ? el("a", { href: part, target: "_blank", rel: "noopener noreferrer" }, part.slice("https://".length)) : part);
}

function pagesOf(source) {
  const first = source.page - source.page_offset, last = (source.page_end || source.page) - source.page_offset;
  return last > first ? `pages ${first}–${last}` : `page ${first}`;
}

// ---- answers --------------------------------------------------------------------------

/** Sources numbered in the order in which the answer uses them. */
function sourcesOf(reply) {
  const cited = new Map(reply.citations.map((c) => [Number(c.marker.slice(1, -1)), c]));
  const order = new Set([...reply.outline.flat().flatMap((s) => s.markers), ...cited.keys()]);
  return [...order].filter((id) => cited.has(id)).map((id, i) => ({ ...cited.get(id), id, number: i + 1 }));
}

function sourceButton(turn, source) {
  return el("button", { type: "button", className: "mark", onclick: () => show(turn, source, true),
    "data-source": source.id, "aria-label": `Source ${source.number}: ${source.title}, ${pagesOf(source)}` }, `${source.number}`);
}

function answerText(turn) {
  const blocks = [], { outline, answer } = turn.reply;
  for (const sentences of outline.length ? outline : [[{ text: answer, markers: [], sources: [], status: "lead" }]]) {
    const bullet = /^\s*(?:[-*•]|\d{1,2}[.)])\s+/.exec(sentences[0].text)?.[0] ?? "";
    const block = el(bullet ? "li" : "p");
    sentences.forEach((s, i) => {
      const sources = turn.sources.filter((source) => s.markers.includes(source.id));
      const words = inline(i ? s.text : s.text.slice(bullet.length));
      let last = words.pop() ?? "";            // the last word and the source numbers stay on one line
      if (typeof last === "string") {
        const cut = last.lastIndexOf(" ") + 1;
        words.push(last.slice(0, cut));
        last = last.slice(cut);
      } else if (last.textContent.length > 24) {
        words.push(last);
        last = "";
      }
      block.append(el("span", { className: `said ${s.status}`, "data-sources": s.sources.join(" ") }, ...words,
        el("span", { className: "tail" }, last, ...sources.map((source) => sourceButton(turn, source)))), " ");
    });
    if (bullet) {
      const kind = /\d/.test(bullet) ? "ol" : "ul";
      if (blocks.at(-1)?.localName !== kind) blocks.push(el(kind));
      blocks.at(-1).append(block);
    } else blocks.push(block);
  }
  return blocks;
}

/** Why some of the answer is underlined in red. */
function doubt(reply) {
  const found = new Set(reply.outline.flat().map((s) => s.status));
  const reasons = [["uncited", "it names no source"], ["weak", "its source uses quite different words"]]
    .filter(([status]) => found.has(status)).map(([, reason]) => reason);
  return reasons.length
    ? el("p", { className: "doubt" }, `Check what is underlined in red before you rely on it: ${reasons.join(", or ")}.`) : null;
}

function sourceList(turn) {
  return el("section", { className: "sources" },
    el("div", {}, el("h3", {}, turn.sources.length === 1 ? "Source" : "Sources"),
      el("button", { type: "button", className: "quiet", onclick: (e) => copy(e.target, asText(turn)) }, "Copy with sources")),
    el("ol", {}, ...turn.sources.map((source) => el("li", { "data-source": source.id }, sourceButton(turn, source),
      el("div", {},
        el("button", { type: "button", className: "cite", tabIndex: -1, onclick: () => show(turn, source, true) },
          el("b", {}, source.title), ` ${sectionOf(source)}, ${pagesOf(source)}`),
        el("q", {}, source.quote || source.snippet))))));
}

const sectionOf = (source) => /^\d/.test(source.section) ? `§${source.section}` : source.section;

function details({ mode: got, latency_ms: took, usage, top_score: score, request_id: id }) {
  const seconds = (...stages) => {
    const ms = stages.reduce((sum, stage) => sum + (took[stage] || 0), 0);
    return ms ? `${(ms / 1000).toFixed(ms < 100 ? 3 : 1)} s` : null;
  };
  const reused = !took.dense && !took.lexical && score > 0;
  const rows = [
    ["Search", seconds("dense", "lexical", "fusion")],
    ["Ranking the passages", seconds("rerank")],
    ["Finding the words to mark", seconds("highlight")],
    ["Writing the answer", seconds("generate")],
    ["Checking the answer", seconds("citation_check", "output_guard")],
    ["In total", reused ? "Reused: the same question was answered before" : seconds("total")],
    ["Best match", score ? `${score.toFixed(2)} out of 1` : null],
    ["Model", usage.model || null],
    ["Length", usage.input_tokens ? `${usage.input_tokens.toLocaleString("en")} tokens read, ${usage.output_tokens} written` : null],
    ["Cost", got === "passages" ? "None: no language model was used"
      : usage.input_tokens && usage.cost_usd !== null ? `$${usage.cost_usd.toFixed(5)}` : null],
    ["Request", id],
  ].filter(([, value]) => value);
  return el("details", {}, el("summary", {}, "Details"),
    el("dl", {}, ...rows.map(([name, value]) => el("div", {}, el("dt", {}, name), el("dd", {}, value)))));
}

const midway = (words) => (/^[a-z]/.test(words) ? `… ${words}` : words);          // it starts in mid-sentence

/** The passages found, when nothing was written: the words closest to the question, in full. */
function passageList(turn) {
  return el("section", { className: "sources passages" },
    el("p", {}, turn.sources.length === 1
      ? "This passage is closest to your question. Nothing was written, so judge for yourself whether it answers it."
      : "These passages are closest to your question. Nothing was written, so judge for yourself whether they answer it."),
    el("div", { className: "actions" }, switchButton(turn),
      el("button", { type: "button", className: "quiet", onclick: (e) => copy(e.target, asText(turn)) }, "Copy passages")),
    el("ol", {}, ...turn.sources.map((source) => el("li", { "data-source": source.id }, sourceButton(turn, source),
      el("div", {},
        el("button", { type: "button", className: "cite", tabIndex: -1, onclick: () => show(turn, source, true) },
          el("b", {}, source.title), ` ${sectionOf(source)}, ${pagesOf(source)}`),
        el("blockquote", {}, ...source.quotes.map((words) =>
          el("p", {}, el("span", { className: "said", "data-sources": source.id }, midway(words))))))))));
}

/** The same question the other way. What it gave before is kept, so going back is free. */
function switchButton(turn) {
  const [other, label] = turn.mode === "answer" ? ["passages", "Show the passages"] : ["answer", "Write an answer"];
  if (!server.modes.includes(other)) return null;
  return el("button", { type: "button", className: "switch", onclick: () => {
    turn.mode = other;
    if (!turn.kept[other]) return retry(turn);
    settle(turn, turn.kept[other]);
    draw(turn);
    if (wide.matches) reveal(turn);
  } }, label);
}

function asText({ question, mode: got, sources, reply }) {
  if (got === "passages") {
    return `${question}\n\n${sources.map((s) => `[${s.number}] ${s.source}\n${s.quotes.map(midway).join("\n")}`).join("\n\n")}\n`;
  }
  const body = reply.outline.map((p) => p.map((s) => s.text.replaceAll("**", "") + sources
    .filter((x) => s.markers.includes(x.id)).map((x) => ` [${x.number}]`).join("")).join(" ")).join("\n\n") || reply.answer;
  return `${question}\n\n${body}\n\nSources\n${sources.map((s) => `[${s.number}] ${s.source}`).join("\n")}\n`;
}

async function copy(button, text) {
  const label = button.dataset.label ??= button.textContent;
  try {
    await navigator.clipboard.writeText(text);
  } catch {                                    // only offered on https and localhost
    const box = el("textarea", { value: text });
    button.after(box);
    box.select();
    document.execCommand("copy");
    box.remove();
  }
  button.textContent = "Copied";
  setTimeout(() => { button.textContent = label; }, 2000);
}

function draw(turn) {
  const { state, reply } = turn, parts = [];
  if (state === "queued") parts.push(el("p", { className: "waiting" }, "Waiting for the question before it."));
  if (state === "asking") parts.push(el("p", { className: "waiting" }, turn.mode === "answer" ? "Searching the documents, then writing the answer " : "Searching the documents ", el("span", { className: "clock" })));
  if (state === "failed") {
    parts.push(el("p", { className: "problem" }, ...linked(turn.problem)), el("div", { className: "actions" },
      el("button", { type: "button", onclick: () => retry(turn) }, "Ask again"),
      turn.mode === "passages" || turn.unwritten ? switchButton(turn) : null));
  }
  if (reply?.guardrails.includes("pii") && reply.question !== turn.question) {
    parts.push(el("p", { className: "doubt" }, `Personal data was taken out before the search. The app read: “${reply.question}”`));
  }
  if (reply?.searched_also.length) {
    parts.push(el("p", { className: "hint" }, `Also searched for: ${reply.searched_also.join(", ")}`));
  }
  if (state === "refused") {
    const [what, why, then] = REFUSALS[reply.refusal_reason] || ["This wasn't answered.", reply.answer, ""];
    parts.push(el("div", { className: "refusal" }, el("p", {}, el("strong", {}, what)), el("p", {}, `${why} ${then}`)),
      NO_PASSAGES.test(reply.refusal_reason) ? null : switchButton(turn), details(reply));
  }
  if (state === "answered") {
    parts.push(...(turn.mode === "passages" ? [passageList(turn)]
      : [el("div", { className: "answer" }, ...answerText(turn)), doubt(reply), sourceList(turn), switchButton(turn)]), details(reply));
  }
  turn.node ??= el("article");
  const focused = turn.node.contains(document.activeElement), title = el("h2", { tabIndex: -1 }, turn.question);
  turn.node.className = `turn ${state}`;
  turn.node.replaceChildren(title, ...parts.filter(Boolean));
  if (focused) title.focus();                  // the button that was pressed is gone, and the title may be out of sight
  return turn.node;
}

function settle(turn, reply) {
  turn.reply = turn.kept[turn.mode] = reply;
  turn.state = reply.refused ? "refused" : "answered";
  turn.sources = sourcesOf(reply);
}

function reveal(turn) {
  if (turn.state === "answered" && turn.sources.length) show(turn, turn.sources[0]);
  else emptyViewer(`Nothing to show here: ${turn.mode === "answer" ? "the question wasn't answered, so no page backs it" : "no passage was found"}.`);
}

async function run(turn) {
  turn.state = "asking";
  draw(turn);
  const start = Date.now(), clock = setInterval(() => {
    turn.node.querySelector(".clock").textContent = `(${Math.round((Date.now() - start) / 1000)} s)`;
  }, 1000);
  try {
    settle(turn, await (await api("/v1/query", { question: turn.question, mode: turn.mode }, turn.key)).json());
  } catch (error) {
    Object.assign(turn, { state: "failed", reply: null, problem: problem(error), unwritten: error.status === 503 });
  }
  clearInterval(clock);
  draw(turn);
  if (turn.key !== key) return;                // the role was changed meanwhile
  $("news").textContent = turn.state === "answered"
    ? (turn.mode === "answer" ? `Answered, with ${plural(turn.sources.length, "source")}.` : `Found ${plural(turn.sources.length, "passage")}.`)
    : turn.state === "refused" ? `Not answered. ${(REFUSALS[turn.reply.refusal_reason] || [""])[0]}` : turn.problem;
  if (follow && wide.matches) reveal(turn);
}

function retry(turn) {
  follow = true;
  turn.state = "queued";
  draw(turn);
  queue = queue.then(() => run(turn));
}

/** One search per line: asked together, questions would share the few passages found for all of them. */
function ask(text) {
  const turns = text.split("\n").map((line) => line.trim()).filter(Boolean)
    .map((question) => ({ question, key, mode, kept: {}, state: "queued" }));
  if (!turns.length) return;
  sessions.set(key, [...turns, ...(sessions.get(key) || [])]);
  $("answers").prepend(...turns.map(draw));
  setWorking(true);
  turns.forEach(retry);
  scrollTo({ top: 0 });
}

// ---- the page behind the answer ----------------------------------------------------------

function setWorking(on) {
  document.body.classList.toggle("working", on);
  $("question").placeholder = on ? "Ask another question" : "Type your question";
  $("viewer").toggleAttribute("open", on && wide.matches);        // beside the answers, not over them
}

function emptyViewer(text = "Choose a source number to see its page here, with the words marked.") {
  view = null;
  select(null);
  $("page-title").textContent = "The page behind the answer";
  $("page-section").textContent = "";
  $("tools").hidden = true;
  $("paper").replaceChildren(el("p", { className: "empty" }, text));
}

function select(turn, source) {
  for (const node of document.querySelectorAll(".on")) node.classList.remove("on");
  if (!turn) return;
  for (const node of turn.node.querySelectorAll(".said, [data-source]")) {
    const ids = (node.dataset.sources ?? node.dataset.source).split(" ");
    const on = node.classList.toggle("on", ids.includes(`${source.id}`));
    if (node.matches(".mark")) node.setAttribute("aria-current", on);
  }
}

/** The page a source stands on, with its words marked. */
async function show(turn, source, asked) {
  follow = false;                              // of several answers, the first stays open
  const { doc_id, title, page, page_end, page_offset, quote, quotes, snippet } = source;
  const publication = library.find((p) => p.doc_id === doc_id && p.title === title)
    || { doc_id, title, first_page: page_offset + 1, pages: Infinity };
  const mine = openViewer(publication, [source.chapter, sectionOf(source)].filter(Boolean).join(", "),
    { source, quotes: quote ? quotes : [snippet] });
  select(turn, source);
  try {
    const wanted = [...new Set([quote || snippet, ...mine.quotes])];       // the first decides which page is opened
    const found = await (await api("/v1/locate", { doc_id, page, page_end, quotes: wanted })).json();
    if (view !== mine) return;                 // another source was chosen meanwhile
    [mine.marks, mine.home] = [found.marks, found.page];
    await turnTo(found.page);
  } catch (error) {
    if (view === mine) wordsOnly(error);
  }
  if (asked && view === mine) $("news").textContent = `Showing page ${$("page").value} of ${title}.`;
}

function browse(publication) {
  follow = false;
  if (wide.matches) setWorking(true);
  select(null);
  openViewer(publication, plural(publication.pages, "page"), { marks: {} });
  turnTo(publication.first_page);
}

function openViewer(publication, subtitle, rest) {
  view = { publication, zoom: 1, ...rest };
  $("page-title").textContent = publication.title;
  $("page-section").textContent = subtitle;
  $("tools").hidden = false;
  $("zoom").textContent = "Larger";
  if (!wide.matches && !$("viewer").open) $("viewer").showModal();
  return view;
}

function quoted() {
  return el("blockquote", {}, ...view.quotes.map((text) => el("p", {}, el("span", { className: "said on" }, text))));
}

/** No page to show (the PDF isn't on this server): the passage's own words still are. */
function wordsOnly(error) {
  const missing = error instanceof ApiError && error.status === 404;
  $("tools").hidden = true;
  $("paper").replaceChildren(el("div", { className: "words" },
    el("p", {}, missing ? "This server doesn't have the page itself. The words it would mark are:" : problem(error)),
    view.quotes ? quoted() : null));
}

async function turnTo(page) {
  const mine = view, { publication } = mine, { first_page: first, pages } = publication;
  if (!Number.isInteger(page)) page = mine.page;
  page = mine.page = Math.min(Math.max(page, first), first + pages - 1);
  const number = page - first + 1, paper = $("paper"), marks = mine.marks[page] || [];
  $("page").value = number;
  $("page-count").textContent = Number.isFinite(pages) ? `of ${pages}` : "";
  $("back").disabled = number === 1;
  $("next").disabled = number === pages;
  const marked = Object.keys(mine.marks).map(Number).filter((n) => n !== page);          // a rule can run over the page end
  mine.elsewhere = marks.length ? marked[0] : mine.home;
  $("to-quote").hidden = !mine.elsewhere || mine.elsewhere === page;
  $("to-quote").textContent = marks.length ? `More on page ${mine.elsewhere - first + 1}` : "Back to the quote";
  if (!paper.querySelector(".sheet")) paper.replaceChildren(el("p", { className: "empty" }, `Opening page ${number}…`));

  const width = Math.min(1800, Math.ceil(paper.clientWidth * mine.zoom * devicePixelRatio / 200) * 200);
  const image = el("img", { alt: `Page ${number} of ${publication.title}` });
  let failed = null;
  try {
    image.src = await picture(publication.doc_id, page, width, true);
    await image.decode();
  } catch (error) {
    failed = error;
  }
  if (view !== mine || mine.page !== page) return;         // something else was opened meanwhile
  if (failed) {
    wordsOnly(failed);
    return;
  }

  const boxes = marks.map(([x0, y0, x1, y1], line) => {
    const box = el("i");
    const percent = (n) => `${(n * 100).toFixed(2)}%`;
    Object.assign(box.style, { left: percent(x0), top: percent(y0), width: percent(x1 - x0), height: percent(y1 - y0),
      animationDelay: `${120 + line * 110}ms` });
    return box;
  });
  const sheet = el("div", { className: "sheet" }, image, el("div", { className: "marks" }, ...boxes));
  if (marks.length && mine.source.number) {
    const tab = el("b", { "aria-hidden": "true" }, `${mine.source.number}`);
    tab.style.top = boxes[0].style.top;
    sheet.append(tab);
  }
  sheet.style.width = `${mine.zoom * 100}%`;
  const unmarked = mine.home === page && !marks.length;
  paper.replaceChildren(...(mine.quotes ? [el("div", { className: unmarked ? "words" : "words small" },
    unmarked ? el("p", {}, "The words couldn't be marked on this page. They are:") : null, quoted())] : []), sheet);
  const top = marks.length ? sheet.offsetTop + marks[0][1] * sheet.offsetHeight - paper.clientHeight * 0.3 : 0;
  paper.scrollTo({ top: wide.matches || mine.zoom > 1 ? top : 0, left: marks.length ? Math.min(...marks.map((m) => m[0])) * sheet.offsetWidth - 40 : 0 });
}

// ---- roles and documents ------------------------------------------------------------------

function cover(publication) {
  const face = el("button", { type: "button", className: "cover", onclick: () => browse(publication),
    "aria-label": `Open ${publication.title}` }, el("span", {}, publication.title));
  picture(publication.doc_id, publication.first_page, 400, false)
    .then((url) => face.replaceChildren(el("img", { src: url, alt: "" })), () => {});       // else the title stays
  return face;
}

async function openLibrary() {
  const mine = key;
  let books = [], note;
  try {
    const documents = await (await api("/v1/documents")).json();
    const rank = ({ title }) => EXAMPLES.findIndex(([name]) => name.test(title));
    books = documents.flatMap(({ doc_id, publications }) => publications.map((p) => ({ ...p, doc_id }))).sort((a, b) => rank(a) - rank(b));
    note = books.length ? `This role can open ${plural(books.length, "document")}. Answers use nothing else.`
      : "This role can't open any document yet.";
  } catch (error) {
    note = problem(error);
  }
  if (mine !== key) return;
  $("own-note").textContent = books.length ? KEPT : note;
  library = books;
  $("shelf-note").textContent = note;
  $("shelf").replaceChildren(...books.map((book) => el("li", {}, cover(book), el("h3", {}, book.title),
    el("p", {}, plural(book.pages, "page")),
    el("div", {}, ...(EXAMPLES.find(([name]) => name.test(book.title))?.[1] || []).map((question) =>
      el("button", { type: "button", className: "example", onclick: () => ask(question) }, question))))));
}

// ---- a written answer, or only the passages ------------------------------------------------

function choose(wanted) {
  const { modes, writer, uses_credit: credit } = server, canWrite = modes.includes("answer");
  mode = modes.includes(wanted) ? wanted : "passages";
  for (const radio of document.getElementsByName("mode")) {
    radio.checked = radio.value === mode;
    radio.disabled = !modes.includes(radio.value);
  }
  $("mode-note").textContent = mode === "answer"
    ? `${writer || "A language model"} writes it from the passages found${credit ? ", which uses your API credit" : ""}.`
    : canWrite ? "Free. No language model is used, and your question stays on this server."
      : "This server can't write answers, because it has no API key. The passages work without one.";
}

async function openModes() {
  const mine = key;
  let wanted = mode;
  try { wanted = localStorage.getItem("mode") || mode; } catch { /* no storage */ }
  try {
    const can = await (await api("/v1/modes")).json();
    if (mine === key) server = can;
  } catch { /* the list of documents says what is wrong */ }
  if (mine === key) choose(wanted);
}

function enter(as) {
  key = as;
  follow = false;
  const turns = sessions.get(key) || [];
  $("answers").replaceChildren(...turns.map((turn) => turn.node));
  emptyViewer();
  setWorking(turns.length > 0);
  openModes();
  openLibrary();
}

// ---- controls ------------------------------------------------------------------------------

document.addEventListener("DOMContentLoaded", () => {
  const box = $("question"), dark = matchMedia("(prefers-color-scheme: dark)"), html = document.documentElement;

  const fit = () => {
    box.style.height = "auto";
    box.style.height = `${box.scrollHeight}px`;
  };
  const send = () => {
    ask(box.value);
    box.value = "";
    fit();
    if (!wide.matches) box.blur();             // puts the phone's keyboard away
  };
  box.addEventListener("input", fit);
  box.addEventListener("keydown", (e) => {
    if (e.key !== "Enter" || e.shiftKey || e.isComposing) return;
    e.preventDefault();
    send();
  });
  $("ask").addEventListener("submit", (e) => {
    e.preventDefault();
    send();
    if (wide.matches) box.focus();
  });

  $("modes").addEventListener("change", (e) => {
    choose(e.target.value);
    try { localStorage.setItem("mode", mode); } catch { /* lasts until the tab closes */ }
  });

  $("role").addEventListener("change", (e) => {
    const own = e.target.value === "own";
    $("own").hidden = !own;
    if (own) $("key").focus();
    else enter(e.target.value);
  });
  $("own").addEventListener("submit", (e) => {
    e.preventDefault();
    const typed = $("key").value.trim();
    if (/^[\x21-\x7e]+$/.test(typed)) enter(typed);          // anything else can't be sent in a header
    else $("own-note").textContent = "A key has only letters, digits and punctuation, without spaces.";
  });

  const isDark = () => (html.dataset.theme ? html.dataset.theme === "dark" : dark.matches);
  const nameTheme = () => { $("theme").textContent = isDark() ? "Light" : "Dark"; };
  $("theme").addEventListener("click", () => {
    html.dataset.theme = isDark() ? "light" : "dark";
    try { localStorage.setItem("theme", html.dataset.theme); } catch { /* lasts until the tab closes */ }
    nameTheme();
  });
  dark.addEventListener("change", nameTheme);
  nameTheme();

  $("back").addEventListener("click", () => turnTo(view.page - 1));
  $("next").addEventListener("click", () => turnTo(view.page + 1));
  $("to-quote").addEventListener("click", () => turnTo(view.elsewhere));
  $("turn").addEventListener("submit", (e) => e.preventDefault());        // Enter also fires "change"
  $("page").addEventListener("change", () => turnTo(view.publication.first_page - 1 + Number($("page").value)));
  $("zoom").addEventListener("click", () => {
    view.zoom = view.zoom > 1 ? 1 : wide.matches ? 1.5 : 2;
    $("zoom").textContent = view.zoom > 1 ? "Smaller" : "Larger";
    turnTo(view.page);
  });
  $("close").addEventListener("click", () => $("viewer").close());
  wide.addEventListener("change", () => {
    if ($("viewer").open) $("viewer").close();
    setWorking(document.body.classList.contains("working"));
  });

  document.addEventListener("keydown", (e) => {
    const typing = /^(?:INPUT|TEXTAREA|SELECT)$/.test(document.activeElement.tagName);
    if (e.key === "/" && !typing && !$("viewer").matches(":modal")) {
      e.preventDefault();
      box.focus();
    }
    if (document.activeElement === $("paper") && view?.zoom === 1 && /^Arrow(?:Left|Right)$/.test(e.key)) {
      turnTo(view.page + (e.key === "ArrowLeft" ? -1 : 1));
    }
  });

  enter(key);
  if (wide.matches) box.focus();
});
