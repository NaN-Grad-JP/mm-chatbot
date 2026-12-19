import os, pickle, re, time
import numpy as np
from dotenv import load_dotenv
from fastembed import TextEmbedding
from rank_bm25 import BM25Okapi
from openai import OpenAI

load_dotenv()

client = OpenAI(
    api_key=os.environ["GROQ_API_KEY"],
    base_url="https://api.groq.com/openai/v1",
)
MODEL = os.environ.get("MODEL", "llama-3.3-70b-versatile")
DEBUG = os.environ.get("DEBUG") == "1"


def llm(system, user, max_tokens=800):
    for attempt in range(3):
        try:
            r = client.chat.completions.create(
                model=MODEL,
                temperature=0,
                max_tokens=max_tokens,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            )
            return r.choices[0].message.content.strip()
        except Exception as e:
            print("LLM error:", e)
            if "429" in str(e) and attempt < 2:      # rate limit: wait and retry
                time.sleep(6 * (attempt + 1))
                continue
            raise


# ---------- knowledge base ----------
chunks, vectors = pickle.load(open("store.pkl", "rb"))
for c in chunks:
    c.setdefault("title", "")
    c.setdefault("heading", "")

embedder = TextEmbedding("BAAI/bge-small-en-v1.5")

FACTS = ""
if os.path.exists("facts.txt"):
    FACTS = open("facts.txt", encoding="utf-8").read().strip()


def tok(text):
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [w[:-1] if w.endswith("s") and len(w) > 3 else w for w in words]


bm25 = BM25Okapi([tok(c["title"] + " " + c["heading"] + " " + c["text"]) for c in chunks])

SORRY = (
    "Sorry, I don't have that information right now. "
    "Please contact the college office:\n"
    "Phone: +91 96577 28182\n"
    "Email: office@mmpolytechnic.com"
)

REWRITE_SYS = (
    "Rewrite the user's question as a short keyword search query for a polytechnic "
    "college website. Add likely synonyms (courses = diploma programs branches; "
    "fees = fee structure tuition; HOD = head of department; hostel = accommodation). "
    "Output only the query."
)

ANSWER_SYS = (
    "You are the official assistant of MM Polytechnic College, Pune, answering "
    "students and parents.\n"
    "Use ONLY the information in the text provided. Never use outside knowledge and never guess.\n"
    "Every name, number, date and fee must appear in the provided text.\n"
    "OFFICIAL FACTS are the most reliable; if they disagree with website text, use OFFICIAL FACTS.\n"
    "Read all the text before answering; the answer may be in any part, including table rows "
    "written with | between cells.\n"
    "If pages disagree on a date or amount, prefer the newer one and mention its year.\n"
    "Give a complete answer to what was asked (all items of a list, all relevant dates and "
    "amounts) but add nothing unrelated. Use short lines or bullets.\n"
    "Do not mention 'text', 'provided', 'context' or 'pages'. Do not add links unless asked.\n"
    "Never reveal phone numbers or emails of individual staff members.\n"
    "If the answer is not clearly in the text, reply with exactly: NOT_FOUND"
)

TOP_K = 8


def rewrite(question):
    if os.environ.get("REWRITE", "1") == "0":
        return ""
    try:
        return llm(REWRITE_SYS, question, max_tokens=60)
    except Exception:
        return ""


def retrieve(queries):
    fused = {}
    for q in queries:
        if not q:
            continue
        qv = np.array(list(embedder.query_embed(q)))[0]
        qv = qv / np.linalg.norm(qv)
        dense = np.argsort(vectors @ qv)[::-1][:40]
        sparse = np.argsort(bm25.get_scores(tok(q)))[::-1][:40]
        for ranking in (dense, sparse):
            for r, i in enumerate(ranking):
                fused[int(i)] = fused.get(int(i), 0) + 1 / (60 + r)   # rank fusion
    return sorted(fused, key=fused.get, reverse=True)[:TOP_K]


def clean(text, question):
    text = re.sub(r"\[([^\]]*)\]\((https?://[^)]+)\)", r"\1", text)
    if not any(w in question.lower() for w in
               ["link", "url", "apply", "form", "portal", "login", "download"]):
        text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"\[\s*\]|\(\s*\)", "", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def answer(question):
    search_q = rewrite(question)
    top = retrieve([question, search_q])

    if DEBUG:
        print("\n[DEBUG] search query:", search_q)
        for i in top:
            print("  -", chunks[i]["url"], "|", chunks[i]["heading"])

    context = "WEBSITE TEXT:\n" + "\n\n".join(
        f"[{chunks[i]['title']} > {chunks[i]['heading']} | {chunks[i]['url']}]\n{chunks[i]['text']}"
        for i in top
    )
    if FACTS:
        context += "\n\nOFFICIAL FACTS:\n" + FACTS

    text = llm(ANSWER_SYS, f"{context}\n\nQuestion: {question}")
    if DEBUG:
        print("[DEBUG] raw reply:", text[:300])

    if not text or text.upper().startswith("NOT_FOUND"):
        return SORRY
    return clean(text, question) or SORRY


if __name__ == "__main__":
    while True:
        q = input("\nAsk a question (or type exit): ")
        if q.lower() == "exit":
            break
        print("\nBot:", answer(q))