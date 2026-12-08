"""Pipeline RAG complet : Loading -> Parsing -> Chunking -> Embeddings -> Indexing
-> Retrieval -> Augmentation -> Generation."""
import os
import re
from pathlib import Path

import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

try:
    import pymupdf  # PyMuPDF >= 1.24.3
except ImportError:  # anciennes versions
    import fitz as pymupdf

try:
    from dotenv import load_dotenv
    load_dotenv()  # lit GROQ_API_KEY dans le fichier .env s'il existe
except ImportError:
    pass

# ---------- Paramètres ----------
DATA_DIR = Path("data")
DB_DIR = "chroma_db"
COLLECTION = "rag_docs"
EMBED_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"  # dimension 384, séquence max = 128 tokens
GROQ_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")  # llama-3.3-70b-versatile est retiré depuis le 16/08/2026
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.2:3b")
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
CHUNK_SIZE = 500       # caractères (~110-130 tokens) : doit rester <= 128 tokens du modèle d'embedding
CHUNK_OVERLAP = 100    # caractères
TOP_K = 4
MIN_SCORE = float(os.environ.get("MIN_SCORE", 0.30))  # similarité cosinus minimale (à calibrer avec evaluate.py)
REFUSAL = "Information insuffisante dans le corpus pour répondre à cette question."

_embedder = None


def get_embedder():
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(EMBED_MODEL)
    return _embedder


# ---------- Étape 1 : Loading ----------
def load_documents(data_dir=DATA_DIR):
    """Charge les PDF et retourne une liste de pages brutes {source, page, text}."""
    pages = []
    pdfs = sorted(Path(data_dir).glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(f"Aucun PDF trouvé dans '{data_dir}/'.")
    for pdf_path in pdfs:
        with pymupdf.open(pdf_path) as doc:
            for i, page in enumerate(doc):
                pages.append({"source": pdf_path.name, "page": i + 1, "text": page.get_text()})
    return pages


# ---------- Étape 2 : Parsing & Preprocessing ----------
def _join_hyphen(m):
    # "informa-\ntion" -> "information" ; "state-\nof-the-art" -> "state-of-the-art" (vrai trait d'union)
    return m.group(1) + ("-" if "-" in m.group(2) else "") + m.group(2)


def clean_text(text):
    """Corrige césures, ligatures, retours à la ligne parasites et espaces multiples."""
    text = text.replace("\ufb01", "fi").replace("\ufb02", "fl").replace("\ufb00", "ff")
    text = re.sub(r"(\w)-\n(\S+)", _join_hyphen, text)    # mots coupés en fin de ligne
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)          # sauts de ligne simples -> espace
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def preprocess_pages(pages):
    cleaned = [{**p, "text": clean_text(p["text"])} for p in pages]
    return [p for p in cleaned if len(p["text"]) > 50]   # supprime les pages vides


# ---------- Étape 3 : Chunking & Metadata ----------
def chunk_documents(pages):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = []
    for p in pages:
        for n, piece in enumerate(splitter.split_text(p["text"])):
            chunks.append({
                "id": f"{p['source']}_p{p['page']}_c{n}",
                "text": piece,
                "metadata": {"source": p["source"], "page": p["page"], "chunk": n},
            })
    return chunks


# ---------- Étapes 4 & 5 : Embeddings + Indexing/Storage ----------
def build_index(chunks):
    """Calcule les embeddings et les stocke dans Chroma (index HNSW, cosinus)."""
    client = chromadb.PersistentClient(path=DB_DIR)
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass
    col = client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})
    texts = [c["text"] for c in chunks]
    embs = get_embedder().encode(texts, normalize_embeddings=True, batch_size=32, show_progress_bar=True)
    for i in range(0, len(chunks), 500):
        j = i + 500
        col.add(ids=[c["id"] for c in chunks[i:j]], documents=texts[i:j],
                embeddings=embs[i:j].tolist(), metadatas=[c["metadata"] for c in chunks[i:j]])
    return col.count(), embs.shape[1]


# ---------- Étape 6 : Retrieval ----------
def retrieve(question, k=TOP_K):
    try:
        col = chromadb.PersistentClient(path=DB_DIR).get_collection(COLLECTION)
    except Exception as e:
        raise RuntimeError("Index introuvable : lancez d'abord « python ingest.py ».") from e
    q = get_embedder().encode([question], normalize_embeddings=True).tolist()
    res = col.query(query_embeddings=q, n_results=k,
                    include=["documents", "metadatas", "distances"])
    return [{"text": d, "metadata": m, "score": 1 - dist}
            for d, m, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])]


# ---------- Étape 7 : Context Augmentation ----------
PROMPT_TEMPLATE = """Tu es un assistant documentaire. Réponds UNIQUEMENT à partir du CONTEXTE ci-dessous.
Si le contexte ne contient pas l'information, réponds exactement : "{refusal}"
Cite tes sources sous la forme [fichier, p.X]. Réponds dans la langue de la question.

CONTEXTE :
{context}

QUESTION : {question}

RÉPONSE :"""


def build_prompt(question, chunks):
    context = "\n\n".join(
        f"[{c['metadata']['source']}, p.{c['metadata']['page']}]\n{c['text']}" for c in chunks)
    return PROMPT_TEMPLATE.format(refusal=REFUSAL, context=context, question=question)


# ---------- Étape 8 : Answer Generation ----------
def get_provider():
    """'groq' si une clé existe (ou si demandé), sinon 'ollama' (LLM local, sans clé)."""
    p = os.environ.get("LLM_PROVIDER", "").lower()
    if p in ("groq", "ollama"):
        return p
    return "groq" if os.environ.get("GROQ_API_KEY") else "ollama"


def llm_name():
    return f"Groq · {GROQ_MODEL}" if get_provider() == "groq" else f"Ollama · {OLLAMA_MODEL}"


def generate_answer(prompt):
    if get_provider() == "groq":
        key = os.environ.get("GROQ_API_KEY")
        if not key:
            raise RuntimeError("GROQ_API_KEY manquante : utilisez Ollama (LLM_PROVIDER=ollama) ou ajoutez la clé dans .env.")
        from groq import Groq  # import ici : inutile si on utilise Ollama
        r = Groq(api_key=key).chat.completions.create(
            model=GROQ_MODEL, temperature=0.1,
            messages=[{"role": "user", "content": prompt}])
        return r.choices[0].message.content.strip()
    import requests
    try:
        r = requests.post(f"{OLLAMA_URL}/api/chat", timeout=300, json={
            "model": OLLAMA_MODEL, "stream": False, "options": {"temperature": 0.1},
            "messages": [{"role": "user", "content": prompt}]})
        r.raise_for_status()
    except requests.exceptions.ConnectionError as e:
        raise RuntimeError("Ollama ne répond pas : installez-le (ollama.com) et lancez l'application Ollama.") from e
    except requests.exceptions.HTTPError as e:
        raise RuntimeError(f"Erreur Ollama : {r.text} (modèle absent ? faites « ollama pull {OLLAMA_MODEL} »)") from e
    return r.json()["message"]["content"].strip()


def answer_question(question, k=TOP_K):
    chunks = retrieve(question, k)
    if not chunks or max(c["score"] for c in chunks) < MIN_SCORE:   # garde-fou hors-corpus
        return {"answer": REFUSAL, "chunks": chunks, "prompt": None, "sources": [], "refused": True}
    prompt = build_prompt(question, chunks)
    answer = generate_answer(prompt)
    refused = REFUSAL in answer
    sources = [] if refused else sorted({(c["metadata"]["source"], c["metadata"]["page"])
                                         for c in chunks if c["score"] >= MIN_SCORE})
    return {"answer": answer, "chunks": chunks, "prompt": prompt, "sources": sources, "refused": refused}
