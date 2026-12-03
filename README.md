# Document Q&A (Kuroshio AI assignment)

Upload 2–3 PDFs, ask questions, get answers grounded **only** in those PDFs with `Source: file, page N` and the exact quote. If the answer isn't there, the app says so.

**Stack:** Python + FastAPI, pypdf, BM25 retrieval, Gemini (free tier) for answers. Plain HTML/JS frontend. Chat history is kept in the browser (localStorage).

## Run locally
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env      # put your own GEMINI_API_KEY in .env (never committed)
uvicorn app:app --reload  # open http://localhost:8000
```

## How I split the PDFs
- **Page first, then size.** Each PDF is read page by page, so every chunk is born with its `(file name, page number)`. That metadata is stored on the chunk and is never inferred by the LLM.
- **Size:** pages up to ~900 characters stay as one chunk. Longer pages are split on line/paragraph boundaries into chunks of ~900 characters.
- **Overlap:** 150 characters carried over from the previous chunk (only within the same page) so a sentence or table row cut at a boundary is still intact in one chunk.
- **Why:** Source citations must be page-accurate, so chunks never cross a page boundary. ~900 chars is small enough for precise retrieval and large enough to keep a table row with its heading. Reports like these are short, so if the whole set is ≤14 chunks all of it is sent to the model; otherwise the top 8 chunks by BM25 are used.
- **Tracking file/page:** each excerpt is passed to the LLM as `[file: X | page: N]`. The LLM must return the file, page and a verbatim quote. The server then **verifies** that the cited file+page was in the context and that the quote really appears in it. Invalid citations are dropped, and an "answer" with no valid source is turned into "not found".

## Avoiding made-up answers
Temperature 0, a strict system prompt (no outside knowledge, mind the exact period/entity such as Q3 vs Q4), structured JSON output (`found`, `answer`, `sources`), plus the server-side citation check above.

## Test results (5 required questions)
### Q1. What was the total energy consumption of the building in Q3 2026?
![Q1](screenshots/q1.png)

### Q2. Which system used the most energy, and what was its share?
![Q2](screenshots/q2.png)

### Q3. When was Chiller 2 serviced?
![Q3](screenshots/q3.png)

### Q4. What is the capacity of the building's solar panels?
![Q4](screenshots/q4.png)

### Q5. What was the total energy cost for Q4 2026?
![Q5](screenshots/q5.png)

## Limitations
Sessions are held in server memory (re-upload after a restart). Scanned/image-only PDFs need OCR, which isn't included.
