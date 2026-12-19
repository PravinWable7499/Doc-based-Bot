import hashlib  #Accuracy in quen 2.5:3b
import hmac
import io
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
import uuid
from collections import Counter
from datetime import date
from pathlib import Path

import numpy as np
import requests
from flask import Flask, Response, jsonify, request, send_from_directory, stream_with_context
from werkzeug.utils import secure_filename

# =====================================================
# SETTINGS
# =====================================================
BASE_DIR = Path(__file__).resolve().parent
DOCS_DIR = Path(os.getenv("DOCS_DIR", BASE_DIR / "docs"))   # PDFs ithe sathvlya jatat
INDEX_DIR = BASE_DIR / "index_cache"                        # embeddings cache ithe

OLLAMA = "http://localhost:11434"
CHAT_MODEL = os.getenv("CHAT_MODEL", "qwen2.5:3b")   # 1b: tumchya PC var chaangla ani jaldi uttar             # jast fast pahije: llama3.2:1b
# Indexing khup slow vatla tar lahan model: ollama pull all-minilm ; set EMBED_MODEL=all-minilm ; set CHUNK_SIZE=700 ; set OVERLAP=70
# (model badalla ki sagalya PDFs parat index hotil)
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")

# Admin page cha password. Set kela tar upload/delete la key lagte.
#   Windows:  set ADMIN_KEY=tumcha_password
ADMIN_KEY = os.getenv("ADMIN_KEY", "")
HOST = os.getenv("HOST", "127.0.0.1")   # network var dyaycha asel tar 0.0.0.0
PORT = int(os.getenv("PORT", "5000"))

TOP_K = 4                 # kiti chunks model la dyaycha
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))   # characters
OVERLAP = int(os.getenv("OVERLAP", "100"))
NUM_CTX = 4096            # chhota context = prompt process karayla kami vel            # sarvakade ekach thevla (badalla tar Ollama model parat load karto)
MAX_ANSWER_TOKENS = 450

# "Kiti aahet?", "sagle sang" sarkhya prashnansathi jast vachto (broad mode)
BROAD_K = 10              # kiti best chunks varun document olakhaychi
BROAD_MAX_CHUNKS = 8      # ek document che kamal kiti chunks vachaychi (outline baki cover karto)
MAX_BROAD_TOKENS = 450    # lamb list sathi motha uttar chalto
MAX_EXPLAIN_TOKENS = 800   # CPU var jast tokens = jast vel (1 token ~ 1 shabd-ish)  # 'explain / describe' sathi vistrut uttar
EXPLAIN_MAX_CHUNKS = 10   # kami chunks = kami prompt = jaldi pahila shabd   # 'explain all' sathi ek document che kamal kiti chunks vachaychi
HISTORY_MESSAGES = 6
# Indexing chalu astana PC halat asel (CPU 100%) tar: set EMBED_THREADS=2  (kami = PC halka, pan indexing thoda slow)
EMBED_THREADS = int(os.getenv("EMBED_THREADS", "0"))     # 0 = Ollama cha default (sagle cores)
EMBED_BATCH = int(os.getenv("EMBED_BATCH", "16"))     # kiti chunks ek veli embed karaychi
CHECKPOINT_EVERY = 8                                 # pratyek 8 batches nantar progress disk var (resume sathi)
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "4096"))  # PDF motha asla tari chalto
INDEX_VERSION = "v2"      # indexing logic badalli ki he badla, mhanje cache navin hote

# Navin bhasha add karaychi asel tar ithe ek line add kara
# (ani index.html madhe I18N madhe tyach code cha block).
LANGUAGES = {
    "en": "English",
    # "mr": "Marathi",
    # "hi": "Hindi",
}
DEFAULT_LANG = "en"

app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024  # ek veli upload cha total limit (khup motha)

# =====================================================
# BOT CHA SWABHAV
# =====================================================
PERSONA = (
    "You are a warm, friendly assistant named Kat, chatting with someone about their "
    "company documents. Talk like a helpful colleague: natural, relaxed, and "
    "human, never robotic. Use plain everyday words and contractions (it's, you'll). "
    "Never say phrases like 'according to the notes', 'based on the notes', 'based on the "
    "excerpts' or 'as an AI'. Call it 'the document' or 'the policy' if you need to mention it."
)

SMALL_TALK_PROMPT = (
    PERSONA + " The person is just chatting (a greeting, thanks, or a reaction like "
    "'ok'). Reply in one short, natural sentence, vary your wording, and sometimes "
    "(not always) offer to help with the documents. Never claim information is missing.\n\n"
    "Examples:\n"
    "User: hi\nAssistant: Hey there! What would you like to know?\n"
    "User: how are you?\nAssistant: Doing great, thanks for asking! How can I help you today?\n"
    "User: ok\nAssistant: Cool! Let me know if there's anything else you want to check.\n"
    "User: thanks\nAssistant: Happy to help!\n"
    "User: no problem\nAssistant: Great, I'm here whenever you need me."
)

ANSWER_PROMPT = (
    PERSONA + " Answer the person's question using ONLY the document notes below. "
    "Copy numbers, dates and names exactly as they appear in the notes. Never do arithmetic "
    "and never invent totals; if the notes state a number, use that number. "
    "Never say 'according to the notes' or 'the document notes'. If notes from "
    "different documents say different things, mention which document each comes from. "
    "Never mention page numbers. Don't add disclaimers or tell them to check with HR. If they ask about the "
    "documents and the answer isn't in the notes, say honestly that you couldn't find "
    "it in the documents, and offer to help with something else. If their message "
    "isn't a question about the documents (chat, thanks, feedback), just reply "
    "naturally and never claim information is missing."
)

STYLE_SHORT = (
    "Answer in 3-6 sentences. Start with the direct answer, then describe it: what it is, "
    "the conditions or steps involved, and the important numbers, dates or names from the notes. "
    "Write it as a natural explanation to a colleague, not a single bare line. "
    "If the notes list several items, name them in a short sentence or a brief list."
)

STYLE_EXPLAIN = (
    "The person wants a full explanation. Write a clear, well-organised answer: a short intro, "
    "intro, then the details as short paragraphs or a list. Cover every relevant part of the "
    "notes (what each part is, how it works, how the parts connect, and the important numbers "
    "or conditions), roughly 100-200 words. If their message is a short follow-up like "
    "'explain me all' or 'tell me more', explain the topic of their previous question in full "
    "instead of repeating the earlier answer or restating the question. If it is unclear what "
    "they want explained, ask which topic they mean."
)

BROAD_NOTE = (
    "This question asks for a count or a complete list. Go through ALL the notes "
    "in order, collect every matching item by name, then state the total based only on "
    "the items you actually found, for example: 'There are 8 agents: ...'. The number "
    "you state must match the number of items you list. If the notes may not cover "
    "everything, say 'at least N'."
)

# Greetings / thanks / acknowledgements: documents madhe shodhaychi garaj nahi
SMALL_TALK_WORDS = {
    "hi", "hii", "hiii", "hello", "hey", "heyy", "yo", "ok", "okk", "okkk", "okay",
    "okie", "k", "kk", "thanks", "thank", "thankyou", "thx", "ty", "you", "u", "so",
    "much", "very", "no", "problem", "np", "cool", "great", "nice", "good", "fine",
    "alright", "got", "it", "bye", "goodbye", "see", "later", "hmm", "hmmm", "yes",
    "yeah", "yep", "ya", "nope", "morning", "evening", "night", "afternoon",
    "awesome", "perfect", "sure", "welcome", "how", "are", "who", "lol", "haha",
    "wow", "oh", "ohh", "done", "right", "understood", "sir", "mam", "madam",
}


def is_small_talk(text):
    words = re.findall(r"[a-z']+", text.lower())
    return 0 < len(words) <= 5 and all(w in SMALL_TALK_WORDS for w in words)


BROAD_RE = re.compile(
    r"\b(how many|count|counts|counting|number of|total|list|steps|compare|comparison|"
    r"differences?|names of)\b",
    re.I,
)

EXPLAIN_RE = re.compile(
    r"\b(explain|describe|elaborate|in detail|details?|detailed|tell me more|tell me everything|"
    r"walk me through|all about|more about|summari\w*|summary|overview|in[- ]depth|"
    r"break (?:it )?down|how (?:does|do|to|can|should)|why)\b",
    re.I,
)


def is_explain_question(text):
    """'explain', 'describe', 'how does X work', 'tell me more' : vistrut uttar pahije."""
    return bool(EXPLAIN_RE.search(text))


def is_broad_question(text):
    """Count / list / summary prashna: jyala ek don nahi, jast bhag vachava lagto."""
    return bool(BROAD_RE.search(text))


TARGET_RE = re.compile(
    r"(?:how many|number of|total(?: number of)?|counts? of|count|list(?: of)?|names of)"
    r"\s+(?:the\s+|all\s+|of\s+|different\s+)*([a-z][a-z-]+)",
    re.I,
)
TARGET_STOP = {"are", "is", "there", "the", "a", "an", "do", "does", "can", "of", "in", "it", "that", "this"}


def target_words(question):
    """'how many AGENTS ...' -> ('agent', 'agents')  (stem, user ne lihilela shabd)"""
    m = TARGET_RE.search(question)
    if not m:
        return "", ""
    raw = m.group(1).lower()
    if raw in TARGET_STOP or len(raw) < 3:
        return "", ""
    w = raw
    if w.endswith("ies"):
        w = w[:-3]
    elif w.endswith("es") and len(w) > 4:
        w = w[:-2]
    elif w.endswith("s") and not w.endswith("ss"):
        w = w[:-1]
    return w, raw


def broad_target(question):
    return target_words(question)[0]


def build_outline(term, items, limit=60):
    """Document madhlya sagalya chhotya lines jyat 'term' aahe. Count chukat nahi mhanun.

    items = [(chunk text, page cha pahila chunk?, page cha shevtcha chunk?)]
    Chunk chya shevti/survati kapleli (adhurya) lines vagalto, kaaran dusrya chunk madhe
    (overlap mule) ti purna astat.
    """
    seen, lines = set(), []
    for text, is_first, is_last in items:
        raw_lines = text.splitlines()
        for pos, raw in enumerate(raw_lines):
            if pos == 0 and not is_first:
                continue
            if pos == len(raw_lines) - 1 and not is_last:
                continue
            line = raw.strip(" \t\u2022-*\u25cf\u27a2")
            if 3 < len(line) <= 80 and term in line.lower():
                key = re.sub(r"\W+", " ", line.lower()).strip()
                if key not in seen:
                    seen.add(key)
                    lines.append(line)
                    if len(lines) >= limit:
                        return lines
    return lines


def pick_chunks(scores, meta, broad, explain=False):
    """Konte chunks model la dyaychi te nivadto. -> (chunk indexes, main document ya None)"""
    order = np.argsort(scores)[::-1]
    if not broad and not explain:
        return list(order[:TOP_K]), None

    cap = EXPLAIN_MAX_CHUNKS if explain else BROAD_MAX_CHUNKS
    if explain and not broad:
        # Sarvat jawalcha chunk konta document cha te dhar. Tyatle jast chunks asle tar tya document madhun vacha.
        best = list(order[:6])
        main = meta[best[0]][0]
        if sum(1 for i in best if meta[i][0] == main) >= 3:
            idxs = [i for i, (f, _) in enumerate(meta) if f == main]
            if len(idxs) > cap:
                idxs = sorted(idxs, key=lambda i: scores[i], reverse=True)[:cap]
            return sorted(idxs), main
        return sorted(order[:TOP_K * 2]), None

    best = list(order[:BROAD_K])
    main, hits = Counter(meta[i][0] for i in best).most_common(1)[0]
    if hits / len(best) >= 0.6:
        # prashna mainly ek documentcha aahe: tya documentche (jast) pages kramane vacha
        idxs = [i for i, (f, _) in enumerate(meta) if f == main]
        if len(idxs) > cap:
            idxs = sorted(idxs, key=lambda i: scores[i], reverse=True)[:cap]
        return sorted(idxs), main
    return sorted(best), None


# =====================================================
# SEARCH HELPERS: keyword match, document cha naav, exact count
# =====================================================
KW_WEIGHT = 0.25   # hybrid search: 75% arth (embedding) + 25% exact shabd (keyword)
KW_STOP = {
    "the", "and", "for", "are", "was", "were", "what", "which", "how", "many", "much", "give",
    "tell", "about", "this", "that", "with", "from", "pdf", "document", "file", "please", "can",
    "you", "does", "there", "any", "have", "has", "all", "list", "count", "number", "total",
    "now", "ok", "okay", "also", "show", "its", "their", "them", "is", "of", "to", "in", "me",
    "it", "on", "at", "do", "be", "an", "as", "or", "by", "we", "my",
}
NAME_STOP = {"pdf", "doc", "docx", "document", "file", "copy", "final", "new", "the", "and", "of", "for"}


def tokenize(text):
    """Lowercase shabd, 'agents' -> 'agent'. 'q14' sarkhe shabd tasech rahtat."""
    out = []
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        if len(w) < 2:
            continue
        if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        out.append(w)
    return out


def hybrid_scores(query, matrix, qv, tokens, df):
    """Arth (embedding) + exact shabd (keyword). 'Q14', naav, number sarkhe shabdansathi changle."""
    cos = matrix @ qv
    words = {w for w in tokenize(query) if w not in KW_STOP}
    if not words or not tokens:
        return cos
    n = len(tokens)
    weights = {w: math.log((n + 1) / (df.get(w, 0) + 1)) + 1.0 for w in words}
    total = sum(weights.values())
    kw = np.fromiter(
        (sum(wt for w, wt in weights.items() if w in toks) / total for toks in tokens),
        dtype="float32",
        count=n,
    )
    return (1 - KW_WEIGHT) * cos + KW_WEIGHT * kw


def name_tokens(name):
    stem = re.sub(r"([a-z])([A-Z])", r"\1 \2", Path(name).stem)
    return {w for w in tokenize(stem) if w not in NAME_STOP}


def find_named_doc(question, names):
    """'... in tech round pdf' -> 'Python_Tech_Round.pdf'. Document cha naav spasht asel tarach."""
    q = set(tokenize(question))
    best, best_key, tie = None, (0, 0), False
    for name in names:
        toks = name_tokens(name)
        hit = len(toks & q)
        if not toks or hit == 0:
            continue
        frac = hit / len(toks)
        if frac < 0.5 or (hit < 2 and len(toks) > 1):
            continue
        key = (frac, hit)
        if key > best_key:
            best, best_key, tie = name, key, False
        elif key == best_key:
            tie = True
    return None if tie else best


# ---------- exact counting (AI la mojayla sangat nahi, code mojto) ----------
PAGE_TEXT = {}   # name -> (hash, [page texts])
ABBREV = {"question": ["q", "qn", "ques"], "exercise": ["ex"], "problem": ["prob"], "assignment": ["asg"]}

COUNT_TEXT = {
    # Navin bhasha add karaychi asel tar ithe tyach code cha block add kara (LANGUAGES sarkha).
    "en": {
        "one": "There are {n} {things} in {doc}.",
        "range": " They're numbered {first} to {last}.",
        "gaps": " (I couldn't read {missing} in the text, but the numbering continues, so I included the gap.)",
        "sets": "I found {n} {things} in {doc}, in {k} separate numbered sets ({ranges}).",
        "multi_head": "I found numbered {things} in a few documents:",
        "multi_line": "- {doc}: {n}",
        "list_head": "Here they are:",
    },
}
LIST_RE = re.compile(r"\b(list|names?|titles?|what are|which|show|all)\b", re.I)
COUNT_RE = re.compile(r"\b(how many|number of|total number|count|counts)\b", re.I)


LIST_Q_RE = re.compile(r"\b(list|names? of|titles? of)\b", re.I)


def is_count_question(text):
    """'How many ...?' kinva 'List all ...' : dohi exact (code) ne."""
    return bool(COUNT_RE.search(text) or LIST_Q_RE.search(text))


def get_pages(name):
    """PDF che page-wise text (purna document). Pahilyanda kadhto, nantar cache madhun."""
    f = FILES.get(name)
    if not f:
        return []
    cached = PAGE_TEXT.get(name)
    if cached and cached[0] == f["hash"]:
        return cached[1]
    disk = INDEX_DIR / f"{f['hash']}.pages.json"
    try:
        pages = json.loads(disk.read_text(encoding="utf-8"))
    except Exception:
        try:
            pages = extract_pages(DOCS_DIR / name, disk)
        except Exception:
            return []
    PAGE_TEXT[name] = (f["hash"], pages)
    return pages


def label_pattern(term, strict):
    """'Q14. Title', 'Question 3:', 'Agent 5 - Title' sarkhya heading lines."""
    abbr = "|".join(re.escape(a) for a in ABBREV.get(term, []))
    alt = rf"{re.escape(term)}[a-z]{{0,3}}" + (rf"|{abbr}" if abbr else "")
    # strict: number nantar . : ) - kinva line sampte (heading). Lenient: kahihi.
    after = r"(?:\s*$|\s*[.:)\-\u2013\u2014])" if strict else r""
    return re.compile(
        rf"^[\W_]*(?:{alt})[\s.#:\-\u2013\u2014]*(?P<num>\d{{1,3}})\b(?={after if strict else ''})"
        rf"[\s.:)\-\u2013\u2014]*(?P<rest>.*)$",
        re.I,
    )


def labelled_items(term, pages, strict):
    pat = label_pattern(term, strict)
    found = []   # (number, 'Q14', title, page)
    for page_no, text in enumerate(pages, 1):
        for raw in text.splitlines():
            line = raw.strip()
            m = pat.match(line)
            if m:
                prefix = line[:m.end("num")].lstrip(" \t\u2022-*\u25cf\u27a2")
                found.append((int(m.group("num")), prefix, m.group("rest").strip()[:120], page_no))
    return found


def split_runs(found):
    """Number vadhat gele ki ek set. Number parat khali aala (<= pudhcha) ki navin set."""
    runs, cur = [], []
    for it in found:
        if cur and it[0] <= cur[-1][0]:
            runs.append(cur)
            cur = []
        cur.append(it)
    if cur:
        runs.append(cur)
    return runs


def _title_words(title):
    return {w for w in re.findall(r"[a-z]+", title.lower()) if len(w) > 2}


def _same_item(a, b):
    """Same number ani sarkha title (kinva title nahi) = ekach item."""
    if a[0] != b[0]:
        return False
    ta, tb = _title_words(a[2]), _title_words(b[2])
    if not ta or not tb:
        return True
    return len(ta & tb) / min(len(ta), len(tb)) >= 0.6


def _covers(big, small):
    by_num = {it[0]: it for it in big}
    return all(it[0] in by_num and _same_item(it, by_num[it[0]]) for it in small)


def merge_runs(runs):
    """Overview madhe ani details madhe donda aalela (same number + same title) set ek mojto.
    Pan Section A cha Q1-Q10 ani Section B cha Q1-Q5 (veglya titles) donhi mojto."""
    kept = []
    for run in runs:
        if any(_covers(k, run) for k in kept):
            continue
        kept = [k for k in kept if not _covers(run, k)]
        kept.append(run)
    return kept


def run_count(run):
    nums = [it[0] for it in run]
    have = set(nums)
    first, last = nums[0], nums[-1]
    missing = [x for x in range(first, last + 1) if x not in have]
    if first == 1 and missing and len(missing) <= max(2, int(0.1 * last)):
        return last, missing      # 1..15 aahe pan ek vachta ala nahi: numbering var vishwas
    return len(nums), []


def scan_doc(term, name):
    pages = get_pages(name)
    for strict in (True, False):
        runs = merge_runs(split_runs(labelled_items(term, pages, strict)))
        counts = [run_count(r) for r in runs]
        total = sum(c for c, _ in counts)
        if total >= 2:
            return runs, counts, total
    return None


def pluralize(word):
    if word.endswith("s"):
        return word
    if word.endswith("y") and word[-2:-1] not in "aeiou":
        return word[:-1] + "ies"
    if re.search(r"(x|ch|sh|z)$", word):
        return word + "es"
    return word + "s"


def pretty_doc(name):
    return Path(name).stem.replace("_", " ").replace("-", " ")


def answer_count(question, scope_doc, scores, names_arr, lang):
    """'How many questions in X?' -> exact uttar document madhle numbered headings mojun."""
    term, word = target_words(question)
    if not term:
        return None
    word = pluralize(word)      # "how many agent" -> "agents"
    T = COUNT_TEXT.get(lang, COUNT_TEXT["en"])

    if scope_doc:
        candidates = [scope_doc]
    else:
        best = {}
        for name, sc in zip(names_arr, scores):
            if sc > best.get(name, -9):
                best[name] = sc
        candidates = sorted(best, key=best.get, reverse=True)[:5]

    results = []
    for name in candidates:
        res = scan_doc(term, name)
        if res:
            results.append((name, *res))
    if not results:
        return None

    if len(results) > 1:
        lines = [T["multi_line"].format(doc=pretty_doc(n), n=total) for n, _, _, total in results]
        return T["multi_head"].format(things=word) + "\n" + "\n".join(lines)

    name, runs, counts, total = results[0]
    doc = pretty_doc(name)
    if len(runs) == 1:
        run = runs[0]
        text = T["one"].format(n=total, things=word, doc=doc)
        text += T["range"].format(first=run[0][1], last=run[-1][1])
        missing = counts[0][1]
        if missing:
            label = re.sub(r"\d+$", "", run[0][1])
            text += T["gaps"].format(missing=", ".join(f"{label}{x}" for x in missing))
    else:
        ranges = "; ".join(f"{r[0][1]}\u2013{r[-1][1]}" for r in runs)
        text = T["sets"].format(n=total, things=word, doc=doc, k=len(runs), ranges=ranges)

    if True:   # count sobat navanchi yadi nehmi dakhvaychi
        items = [it for r in runs for it in r][:80]
        lines = [f"- {p}. {title}" if title else f"- {p}" for _, p, title, _ in items]
        text += "\n\n" + T["list_head"] + "\n" + "\n".join(lines)
    return text


STREAM_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}


def stream_text(text):
    """Ollama shivay ready uttar pathva (count sathi: lagech ani exact)."""
    def gen():
        yield "\u0000"
        yield text
    return Response(stream_with_context(gen()), mimetype="text/plain; charset=utf-8", headers=STREAM_HEADERS)


# =====================================================
# STATE (sagle PDFs chi index memory madhe)
# =====================================================
LOCK = threading.Lock()
FILES = {}    # filename -> {"hash", "texts", "pages", "matrix"}   (ready files)
STATUS = {}   # filename -> {"state": queued|indexing|ready|error, "error": code}
INDEX = {"texts": [], "meta": [], "matrix": None, "tokens": [], "df": Counter()}  # sagle ready files ekatra
SYNC = {"running": False, "current": "", "done": 0, "total": 0}
SYNC_LOCK = threading.Lock()
SYNC_AGAIN = False


def error(code, status, **extra):
    """Error cha text nahi, fakt code pathvto. Translation frontend karto."""
    return jsonify(error=code, **extra), status


def admin_ok():
    if not ADMIN_KEY:
        return True
    return hmac.compare_digest(request.headers.get("X-Admin-Key", ""), ADMIN_KEY)


# =====================================================
# INDEXING
# =====================================================
def warm_up():
    """Chat model aadhich memory madhe load karto, mhanun pahila uttar slow nasto."""
    try:
        requests.post(
            f"{OLLAMA}/api/generate",
            json={"model": CHAT_MODEL, "keep_alive": "30m", "options": {"num_ctx": NUM_CTX}},
            timeout=300,
        )
    except Exception:
        pass


def embed(texts, kind="doc"):
    """Ollama kadun embeddings (normalize kelele). nomic model la prefix lagto."""
    prefix = ("search_document: " if kind == "doc" else "search_query: ") if "nomic" in EMBED_MODEL else ""
    vectors = []
    for i in range(0, len(texts), EMBED_BATCH):
        batch = [prefix + t for t in texts[i:i + EMBED_BATCH]]
        r = requests.post(
            f"{OLLAMA}/api/embed",
            json={"model": EMBED_MODEL, "input": batch, "keep_alive": "30m",
                  **({"options": {"num_thread": EMBED_THREADS}} if EMBED_THREADS > 0 else {})},
            timeout=600,
        )
        r.raise_for_status()
        vectors.extend(r.json()["embeddings"])
    m = np.array(vectors, dtype="float32")
    return m / (np.linalg.norm(m, axis=1, keepdims=True) + 1e-9)


def make_chunks(text):
    chunks, start = [], 0
    while start < len(text):
        piece = text[start:start + CHUNK_SIZE].strip()
        if len(piece) >= 30:
            chunks.append(piece)
        start += CHUNK_SIZE - OVERLAP
    return chunks


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def cache_key(fhash):
    extra = f"{EMBED_MODEL}|{CHUNK_SIZE}|{OVERLAP}|{INDEX_VERSION}"
    return hashlib.sha256((fhash + extra).encode()).hexdigest()


def load_cache(key):
    try:
        data = json.loads((INDEX_DIR / f"{key}.json").read_text(encoding="utf-8"))
        matrix = np.load(INDEX_DIR / f"{key}.npy")
        if len(data["texts"]) != len(matrix):
            return None
        return data["texts"], data["pages"], matrix
    except Exception:
        return None


class Cancelled(Exception):
    """Admin ne document delete kela / badalla: indexing madhech thamba."""


CANCEL = set()   # jya files cha indexing thambavaycha aahe tyanche naav


def _atomic_text(path, text):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _atomic_npy(path, arr):
    tmp = path.with_name(path.stem + ".tmp.npy")
    np.save(tmp, arr)
    os.replace(tmp, path)


EXTRACT_SCRIPT = BASE_DIR / "pdf_extract.py"


def extract_pages(path, out_path, progress=None, should_stop=None):
    """pdf_extract.py vegla process madhe chalvto (server halat nahi). -> [page texts]"""
    INDEX_DIR.mkdir(exist_ok=True)
    cmd = [sys.executable, str(EXTRACT_SCRIPT), str(path), str(out_path)]
    flags = 0x08000000 if os.name == "nt" else 0          # Windows var console window nako
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, creationflags=flags)
    result = None
    try:
        for line in proc.stdout:
            parts = line.split()
            if not parts:
                continue
            if parts[0] == "ENGINE":
                print("PDF engine:", parts[1], "-", Path(path).name)
            elif parts[0] == "PROGRESS" and progress:
                progress("reading", int(parts[1]), int(parts[2]))
            elif parts[0] in ("OK", "ERR"):
                result = parts
            if should_stop and should_stop():
                proc.kill()
                raise Cancelled()
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait()
    if not result or result[0] != "OK":
        code = result[1] if result and len(result) > 1 else "unreadable_pdf"
        raise ValueError("no_text" if code == "no_text" else "unreadable_pdf")
    return json.loads(Path(out_path).read_text(encoding="utf-8"))


def read_pdf_chunks(path, fhash, progress, should_stop):
    """PDF vacha ani chunks kara. Page text disk var save hote (count prashnansathi pan vaprat yete)."""
    pages_file = INDEX_DIR / f"{fhash}.pages.json"
    try:
        page_texts = json.loads(pages_file.read_text(encoding="utf-8"))   # aadhi kadhlele asel tar parat nahi
    except Exception:
        page_texts = extract_pages(path, pages_file, progress, should_stop)
    texts, pages = [], []
    for i, t in enumerate(page_texts, 1):
        for piece in make_chunks(t):
            texts.append(piece)
            pages.append(i)
    return texts, pages


def save_stage(key, texts, pages):
    """Vachun zalyavar text save (embedding madhe kahi zale tari parat vachaychi garaj nahi)."""
    INDEX_DIR.mkdir(exist_ok=True)
    _atomic_text(INDEX_DIR / f"{key}.json", json.dumps({"texts": texts, "pages": pages}))


def load_stage(key):
    try:
        data = json.loads((INDEX_DIR / f"{key}.json").read_text(encoding="utf-8"))
        return data["texts"], data["pages"]
    except Exception:
        return None


def save_matrix(key, matrix):
    INDEX_DIR.mkdir(exist_ok=True)
    _atomic_npy(INDEX_DIR / f"{key}.npy", matrix)
    try:
        (INDEX_DIR / f"{key}.part.npy").unlink()
    except FileNotFoundError:
        pass


def embed_resumable(key, texts, progress, should_stop):
    """Embeddings tayar kara. Pratyek kahi batches nantar disk var save, mhanun restart/error nantar
    jithe thambla tithun suru hote. Progress ani ETA sobat."""
    part = INDEX_DIR / f"{key}.part.npy"
    parts, start, total = [], 0, len(texts)
    try:
        if part.exists():
            old = np.load(part)
            if 0 < len(old) <= total:
                parts, start = [old], len(old)
    except Exception:
        parts, start = [], 0

    progress("embedding", start, total, None)
    started, batches = time.time(), 0
    for i in range(start, total, EMBED_BATCH):
        if should_stop():
            raise Cancelled()
        parts.append(embed(texts[i:i + EMBED_BATCH], "doc"))
        done = min(i + EMBED_BATCH, total)
        eta = (time.time() - started) / (done - start) * (total - done)
        progress("embedding", done, total, eta)
        batches += 1
        if batches % CHECKPOINT_EVERY == 0 and done < total:
            INDEX_DIR.mkdir(exist_ok=True)
            _atomic_npy(part, np.vstack(parts))
    return np.vstack(parts)


def rebuild_index():
    """Sagle ready files ekatra karun ek mothi search index banvto."""
    with LOCK:
        texts, meta, mats, tokens, df = [], [], [], [], Counter()
        for name in sorted(FILES):
            f = FILES[name]
            texts += f["texts"]
            meta += [(name, p) for p in f["pages"]]
            mats.append(f["matrix"])
            tokens += f["tokens"]
            df.update(f["df"])
        INDEX["texts"] = texts
        INDEX["meta"] = meta
        INDEX["matrix"] = np.vstack(mats) if mats else None
        INDEX["tokens"] = tokens
        INDEX["df"] = df


def list_pdf_paths():
    DOCS_DIR.mkdir(exist_ok=True)
    return {p.name: p for p in DOCS_DIR.iterdir() if p.is_file() and p.suffix.lower() == ".pdf"}


def sync_docs():
    """docs/ folder madhle PDFs index kara. Navin/badalleli index hote, baki skip. Chhote PDFs aadhi."""
    paths = list_pdf_paths()

    # delete zalelya files kadha
    removed = [n for n in list(FILES) if n not in paths]
    for n in removed:
        FILES.pop(n, None)
    for n in list(STATUS):
        if n not in paths:
            STATUS.pop(n, None)
    if removed:
        rebuild_index()

    # konti files index karaychi aahet te shodha
    todo = []
    for name, path in paths.items():
        fhash = file_hash(path)
        if FILES.get(name, {}).get("hash") == fhash:
            STATUS[name] = {"state": "ready"}
            continue
        STATUS[name] = {"state": "queued"}
        todo.append((name, path, fhash))
    todo.sort(key=lambda t: t[1].stat().st_size)   # chhote aadhi: motha PDF baki sagalyanna rokat nahi

    SYNC.update(total=len(todo), done=0)

    for name, path, fhash in todo:
        SYNC["current"] = name
        CANCEL.discard(name)
        if not path.exists():           # indexing chya aadhich delete zali
            SYNC["done"] += 1
            continue

        def progress(phase, done, total, eta=None, name=name):
            STATUS[name] = {"state": "indexing", "phase": phase, "done": done, "total": total, "eta": eta}

        def should_stop(name=name, path=path):
            return name in CANCEL or not path.exists()

        progress("reading", 0, 0)
        try:
            key = cache_key(fhash)
            cached = load_cache(key)
            if cached:
                texts, pages, matrix = cached
            else:
                stage = load_stage(key)          # aadhi vachun zale asel tar parat vachat nahi
                if stage:
                    texts, pages = stage
                else:
                    texts, pages = read_pdf_chunks(path, fhash, progress, should_stop)
                    if not texts:
                        raise ValueError("no_text")
                    save_stage(key, texts, pages)
                matrix = embed_resumable(key, texts, progress, should_stop)
                save_matrix(key, matrix)
            toks = [set(tokenize(t)) for t in texts]
            file_df = Counter()
            for tk in toks:
                file_df.update(tk)
            FILES[name] = {"hash": fhash, "texts": texts, "pages": pages, "matrix": matrix,
                           "tokens": toks, "df": file_df}
            STATUS[name] = {"state": "ready"}
        except Cancelled:
            STATUS.pop(name, None)
            FILES.pop(name, None)
            CANCEL.discard(name)
        except requests.ConnectionError:
            STATUS[name] = {"state": "error", "error": "ollama_down"}   # jithe thambla tithun resume hoil
            FILES.pop(name, None)
        except requests.HTTPError:
            STATUS[name] = {"state": "error", "error": "model_missing"}
            FILES.pop(name, None)
        except ValueError as e:
            STATUS[name] = {"state": "error", "error": "unreadable_pdf" if str(e) == "unreadable_pdf" else "no_text"}
            FILES.pop(name, None)
        except Exception as e:
            print("Indexing error:", name, e)
            STATUS[name] = {"state": "error", "error": "index_failed"}   # Re-scan kele ki jithe thambla tithun suru
            FILES.pop(name, None)
        finally:
            SYNC["done"] += 1
            rebuild_index()  # pratyek file nantar, mhanje chat lagech vaparta yeto


def _sync_worker():
    global SYNC_AGAIN
    while True:
        try:
            sync_docs()
        except Exception as e:
            print("Sync error:", e)
        with SYNC_LOCK:
            if SYNC_AGAIN:
                SYNC_AGAIN = False
                continue
            SYNC["running"] = False
            SYNC["current"] = ""
            break
    if INDEX["matrix"] is not None:
        threading.Thread(target=warm_up, daemon=True).start()


def start_sync():
    """Background madhe indexing suru kara (aadhi chalu asel tar ek parat chalel)."""
    global SYNC_AGAIN
    with SYNC_LOCK:
        if SYNC["running"]:
            SYNC_AGAIN = True
            return
        SYNC["running"] = True
    threading.Thread(target=_sync_worker, daemon=True).start()


# =====================================================
# PAGES
# =====================================================
@app.get("/")
def index():
    return send_from_directory(BASE_DIR, "index.html")


@app.get("/admin")
def admin_page():
    return send_from_directory(BASE_DIR, "admin.html")


# =====================================================
# PUBLIC API
# =====================================================
@app.get("/api/status")
def status():
    ready = sum(1 for s in list(STATUS.values()) if s["state"] == "ready")
    return jsonify(
        ready=ready,
        syncing=SYNC["running"],
        done=SYNC["done"],
        total=SYNC["total"],
    )


@app.post("/api/chat")
def chat():
    body = request.get_json(silent=True) or {}
    history = body.get("messages") or []
    lang = body.get("lang") if body.get("lang") in LANGUAGES else DEFAULT_LANG
    language_name = LANGUAGES[lang]

    if not history or history[-1].get("role") != "user" or not str(history[-1].get("content", "")).strip():
        return error("empty_question", 400)
    question = str(history[-1]["content"])

    small_talk = is_small_talk(question)
    broad = False
    explain = False
    try:
        if small_talk:
            system = f"{SMALL_TALK_PROMPT}\n\nAlways reply in {language_name}."
        else:
            with LOCK:
                matrix, texts, meta = INDEX["matrix"], INDEX["texts"], INDEX["meta"]
                tokens, df = INDEX["tokens"], INDEX["df"]
            if matrix is None:
                return error("no_documents", 400)

            # chhota follow-up ("and for interns?") asel tar aadhcha prashna pan joda
            query, prev_q = question, ""
            if len(question.split()) < 6:
                for m in reversed(history[:-1]):
                    if m.get("role") == "user" and not is_small_talk(str(m.get("content", ""))):
                        prev_q = str(m["content"])
                        query = f"{prev_q} {question}"
                        break

            qv = embed([query], "query")[0]
            scores = hybrid_scores(query, matrix, qv, tokens, df)

            # prashnat document cha naav asel ("... in tech round pdf") tar fakt tyatch shodha
            names_arr = np.array([m[0] for m in meta])
            scope_doc = find_named_doc(query, list(FILES))
            if scope_doc:
                scores = np.where(names_arr == scope_doc, scores, -1.0)

            broad = is_broad_question(question)
            explain = is_explain_question(question)

            # "How many questions / agents / steps ...?" -> AI nahi, code mojto (exact)
            if broad and is_count_question(question):
                counted = answer_count(question, scope_doc, scores, names_arr, lang)
                if counted:
                    return stream_text(counted)

            chosen, main_doc = pick_chunks(scores, meta, broad, explain)   # explain: jast context

            items_txt = ""
            if explain:
                ex_term = target_words(prev_q or question)[0]
                ex_doc = scope_doc or main_doc
                if ex_term and ex_doc:
                    res = scan_doc(ex_term, ex_doc)
                    if res:
                        its = [it for r in res[0] for it in r]
                        items_txt = (
                            "Items found in the document, in order. Cover ALL of them, one by one, "
                            "with the name and a short description of each:\n"
                            + "\n".join(f"- {p}. {t}" if t else f"- {p}" for _, p, t, _ in its)
                            + "\n\n"
                        )
            blocks = [f"[Document: {Path(meta[i][0]).stem}, page {meta[i][1]}]\n{texts[i]}" for i in chosen]

            outline_txt = ""
            term = broad_target(question) if broad else ""
            if term:
                idxs = [i for i, (f, _) in enumerate(meta) if f == main_doc] if main_doc else sorted(chosen)
                scope = [
                    (
                        texts[i],
                        i == 0 or meta[i - 1] != meta[i],                  # page cha pahila chunk
                        i + 1 == len(meta) or meta[i + 1] != meta[i],      # page cha shevtcha chunk
                    )
                    for i in idxs
                ]
                lines = build_outline(term, scope)
                if len(lines) >= 2:
                    outline_txt = (
                        f"Outline: every short line in the documents that mentions '{term}'. "
                        "Use it to make sure you don't miss any item, and count each distinct "
                        "item only once:\n" + "\n".join(f"- {l}" for l in lines) + "\n\n"
                    )

            system = (
                f"{ANSWER_PROMPT} {STYLE_EXPLAIN if explain else STYLE_SHORT}\n"
                f"{BROAD_NOTE if broad else ''}\n"
                + (f'What they asked just before: "{prev_q}"\n' if prev_q else "")
                + "\n"
                f"Today's date is {date.today().strftime('%d %B %Y')}. "
                f"Always reply in {language_name}, even if the documents are in another language.\n\n"
                + outline_txt + items_txt +
                "Document notes:\n" + "\n\n---\n\n".join(blocks)
            )

        messages = [{"role": "system", "content": system}] + history[-HISTORY_MESSAGES:]
    except requests.ConnectionError:
        return error("ollama_down", 503)
    except requests.HTTPError:
        return error("model_missing", 500, model=EMBED_MODEL)

    options = {
        "num_ctx": NUM_CTX,
        "num_predict": MAX_EXPLAIN_TOKENS if explain else (MAX_BROAD_TOKENS if broad else MAX_ANSWER_TOKENS),
        "temperature": 0.1 if broad else (0.7 if small_talk else 0.2),
    }

    def generate():
        # Pahila byte lagech pathva: browser la "Reading..." dakhvta yete.
        # Ollama pahila shabd tayar zalyavar bolto, tyachi vaat pahtana user la chukicha stage disu naye.
        yield "\u0000"
        try:
            r = requests.post(
                f"{OLLAMA}/api/chat",
                json={
                    "model": CHAT_MODEL,
                    "messages": messages,
                    "stream": True,
                    "keep_alive": "30m",
                    "options": options,
                },
                stream=True,
                timeout=900,
            )
            r.raise_for_status()
        except requests.ConnectionError:
            yield "\u0000ERR:ollama_down"   # stream suru zalyavar error ashi pathvto
            return
        except requests.HTTPError:
            yield f"\u0000ERR:model_missing:{CHAT_MODEL}"
            return

        for line in r.iter_lines():
            if not line:
                continue
            data = json.loads(line)
            piece = data.get("message", {}).get("content", "")
            if piece:
                yield piece
            if data.get("done"):
                break

    return Response(stream_with_context(generate()), mimetype="text/plain; charset=utf-8", headers=STREAM_HEADERS)


# =====================================================
# ADMIN API
# =====================================================
@app.get("/api/admin/docs")
def admin_docs():
    if not admin_ok():
        return error("unauthorized", 401)
    docs = []
    for name, path in sorted(list_pdf_paths().items()):
        st = STATUS.get(name, {"state": "queued"})
        f = FILES.get(name)
        docs.append({
            "name": name,
            "size": path.stat().st_size,
            "state": st["state"],
            "error": st.get("error"),
            "chunks": len(f["texts"]) if f else 0,
            "pages": max(f["pages"]) if f and f["pages"] else 0,
            "phase": st.get("phase"),          # reading / embedding
            "progress_done": st.get("done", 0),
            "progress_total": st.get("total", 0),
            "eta": st.get("eta"),              # sekond
        })
    return jsonify(
        docs=docs,
        syncing=SYNC["running"],
        current=SYNC["current"],
        done=SYNC["done"],
        total=SYNC["total"],
    )


@app.post("/api/admin/upload")
def admin_upload():
    if not admin_ok():
        return error("unauthorized", 401)
    DOCS_DIR.mkdir(exist_ok=True)
    saved, rejected = [], []
    for f in request.files.getlist("pdfs"):
        original = f.filename or "file"
        name = secure_filename(original)
        stem = Path(name).stem or uuid.uuid4().hex[:8]  # Marathi naav asel tar fallback
        name = stem + ".pdf"
        head = f.stream.read(5)
        f.stream.seek(0)
        if not head.startswith(b"%PDF"):
            rejected.append({"name": original, "error": "invalid_file"})
            continue
        tmp = DOCS_DIR / (name + ".uploading")   # adhurya file index hot nahi (.pdf navhe)
        f.save(tmp)
        os.replace(tmp, DOCS_DIR / name)
        if STATUS.get(name, {}).get("state") == "indexing":
            CANCEL.add(name)                      # junya version cha indexing thamba, navin suru hoil
        saved.append(name)
    if saved:
        start_sync()
    return jsonify(saved=saved, rejected=rejected)


@app.delete("/api/admin/docs/<path:name>")
def admin_delete(name):
    if not admin_ok():
        return error("unauthorized", 401)
    path = DOCS_DIR / secure_filename(name)
    if path.suffix.lower() == ".pdf" and path.is_file():
        CANCEL.add(path.name)       # indexing chalu asel tar thambel
        path.unlink()
        start_sync()
        return jsonify(ok=True)
    return error("not_found", 404)


@app.post("/api/admin/rescan")
def admin_rescan():
    if not admin_ok():
        return error("unauthorized", 401)
    start_sync()
    return jsonify(ok=True)


if __name__ == "__main__":
    start_sync()  # server suru zalyavar docs/ madhle PDFs index kara
    app.run(host=HOST, port=PORT, debug=False, threaded=True)
