import io, json, math, os, re, uuid
from collections import Counter

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from pypdf import PdfReader

load_dotenv()
KEY = os.getenv("GEMINI_API_KEY", "")
MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
MAX_CHARS, OVERLAP = 900, 150
SESSIONS: dict = {}  # session_id -> {"chunks": [...], "files": [...]}

app = FastAPI()


# ---------- chunking: page-first, so file + page are never lost ----------
def chunk_page(text: str):
    text = re.sub(r"[ \t]+", " ", text).strip()
    if not text:
        return []
    if len(text) <= MAX_CHARS:
        return [text]
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    chunks, cur = [], ""
    for line in lines:
        if cur and len(cur) + len(line) + 1 > MAX_CHARS:
            chunks.append(cur)
            cur = cur[-OVERLAP:] + "\n" + line  # overlap tail of previous chunk
        else:
            cur = (cur + "\n" + line) if cur else line
    if cur:
        chunks.append(cur)
    return chunks


def tok(s):
    return re.findall(r"[a-z0-9]+", s.lower())


def bm25_top(chunks, query, k=8, k1=1.5, b=0.75):
    docs = [tok(c["text"]) for c in chunks]
    avg = sum(map(len, docs)) / max(len(docs), 1)
    df = Counter(t for d in docs for t in set(d))
    n, q = len(docs), set(tok(query))
    scores = []
    for d, c in zip(docs, chunks):
        tf, s = Counter(d), 0.0
        for t in q:
            if t in tf:
                idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
                s += idf * tf[t] * (k1 + 1) / (tf[t] + k1 * (1 - b + b * len(d) / avg))
        scores.append((s, c))
    scores.sort(key=lambda x: -x[0])
    return [c for s, c in scores[:k]]


# ---------- API ----------
@app.post("/api/upload")
async def upload(files: list[UploadFile] = File(...)):
    if not 1 <= len(files) <= 3:
        raise HTTPException(400, "Please upload 1 to 3 PDFs.")
    chunks, names = [], []
    for f in files:
        if not f.filename.lower().endswith(".pdf"):
            raise HTTPException(400, f"{f.filename} is not a PDF.")
        try:
            reader = PdfReader(io.BytesIO(await f.read()))
        except Exception:
            raise HTTPException(400, f"Could not read {f.filename}.")
        names.append(f.filename)
        for i, page in enumerate(reader.pages, start=1):
            for part in chunk_page(page.extract_text() or ""):
                chunks.append({"file": f.filename, "page": i, "text": part})
    if not chunks:
        raise HTTPException(400, "No extractable text found (scanned PDF?).")
    sid = str(uuid.uuid4())
    SESSIONS[sid] = {"chunks": chunks, "files": names}
    return {"session_id": sid, "files": names, "chunks": len(chunks)}


class Ask(BaseModel):
    session_id: str
    question: str
    history: list[dict] = []


SYSTEM = """You answer questions using ONLY the provided document excerpts.
Rules:
- Never use outside knowledge. Never guess or estimate. Do not do speculative inference.
- If the excerpts do not contain the answer, set found=false and say plainly that the answer is not in the uploaded documents.
- Pay attention to exact period/entity (e.g. Q3 vs Q4, Chiller 1 vs Chiller 2, year). A different period or entity is NOT an answer.
- If found=true, list every source used with file, page, and a short verbatim quote (under 25 words) copied exactly from the excerpt.
- Prior chat turns are for resolving follow-ups only; they are not sources.
Return JSON: {"found": bool, "answer": string, "sources": [{"file": string, "page": int, "quote": string}]}"""


def norm(s):
    return re.sub(r"\s+", " ", s).strip().lower()


@app.post("/api/ask")
async def ask(req: Ask):
    sess = SESSIONS.get(req.session_id)
    if not sess:
        raise HTTPException(404, "Session expired. Please re-upload your PDFs.")
    if not KEY:
        raise HTTPException(500, "GEMINI_API_KEY is not set on the server.")
    chunks = sess["chunks"]
    ctx = chunks if len(chunks) <= 14 else bm25_top(chunks, req.question)
    excerpts = "\n\n".join(f"[file: {c['file']} | page: {c['page']}]\n{c['text']}" for c in ctx)
    hist = "\n".join(f"{m['role']}: {m['text']}" for m in req.history[-6:])
    prompt = f"EXCERPTS:\n{excerpts}\n\nCHAT SO FAR:\n{hist or '(none)'}\n\nQUESTION: {req.question}"
    body = {
        "systemInstruction": {"parts": [{"text": SYSTEM}]},
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0, "responseMimeType": "application/json"},
    }
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"
    async with httpx.AsyncClient(timeout=60) as cl:
        r = await cl.post(url, json=body, headers={"x-goog-api-key": KEY})
    if r.status_code != 200:
        raise HTTPException(502, f"LLM error {r.status_code}: {r.text[:200]}")
    try:
        data = json.loads(r.json()["candidates"][0]["content"]["parts"][0]["text"])
    except Exception:
        raise HTTPException(502, "LLM returned an unreadable response.")

    # guardrail: keep only sources that really exist in the retrieved text
    valid = []
    for s in data.get("sources", []) if data.get("found") else []:
        match = [c for c in ctx if c["file"] == s.get("file") and c["page"] == s.get("page")]
        if match:
            ok = any(norm(s.get("quote", "")) in norm(c["text"]) for c in match)
            valid.append({"file": s["file"], "page": s["page"], "quote": s["quote"] if ok else ""})
    if data.get("found") and not valid:
        return {"found": False, "answer": "I couldn't find this in the uploaded documents.", "sources": []}
    if not data.get("found"):
        return {"found": False, "answer": data.get("answer") or "This isn't in the uploaded documents.", "sources": []}
    return {"found": True, "answer": data["answer"], "sources": valid}


@app.get("/")
def index():
    return FileResponse("static/index.html")


app.mount("/static", StaticFiles(directory="static"), name="static")
