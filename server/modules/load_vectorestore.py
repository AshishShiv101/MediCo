# modules/load_vectorestore.py
import os
import re
import time
from pathlib import Path
from dotenv import load_dotenv
from tqdm.auto import tqdm

# Document loader / splitter / embedding imports
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()  # read .env for local development

# config (read from env)
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_ENV = os.getenv("PINECONE_ENV", "us-east-1")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "medico_index")

# embedding dimension: adjust to match your embedding model (1536 is common; change to 768 if necessary)
EMBED_DIM = int(os.getenv("EMBED_DIM", "1536"))

# ensure local upload dir
UPLOAD_DIR = "./uploaded_docs"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# ensure env var exists for local libraries that expect it
if GOOGLE_API_KEY:
    os.environ["GOOGLE_API_KEY"] = GOOGLE_API_KEY


# ---- Pinecone helpers (lazy init) ----
_pinecone_client = None


def sanitize_index_name(name: str) -> str:
    n = name.lower()
    n = re.sub(r"[^a-z0-9\-]+", "-", n)
    n = re.sub(r"-{2,}", "-", n)
    n = n.strip("-")
    if not n:
        raise ValueError(
            "Index name sanitized to empty string; provide a different name.")
    return n[:63]


def get_pinecone_client(api_key: str | None = None, environment: str | None = None):
    """
    Return an initialized pinecone client (modern Pinecone class) or the classic pinecone module.
    Initializes once and caches the client.
    """
    global _pinecone_client
    if _pinecone_client is not None:
        return _pinecone_client

    api_key = api_key or PINECONE_API_KEY or os.getenv("PINECONE_API_KEY")
    if not api_key:
        raise RuntimeError(
            "PINECONE_API_KEY not found. Set environment variable or pass api_key.")

    # Import inside function to avoid import-time side-effects
    try:
        # Modern client style (v3+)
        from pinecone import Pinecone

        pc = Pinecone(api_key=api_key)
        _pinecone_client = pc
        return _pinecone_client
    except Exception:
        # Fall back to classic pinecone module
        try:
            import pinecone as pine
            # classic pine.init
            try:
                pine.init(api_key=api_key,
                          environment=environment or PINECONE_ENV)
            except Exception:
                # ignore if already initialized or init not required
                pass
            _pinecone_client = pine
            return _pinecone_client
        except Exception as exc:
            raise RuntimeError(
                "Failed to import or initialize any Pinecone client: " + str(exc)) from exc


def _list_indexes_best_effort(pc):
    """
    Return a list of index names visible to the provided client object (best-effort).
    """
    # modern client: pc.list_indexes() may return object with .names() or plain list
    try:
        lst = pc.list_indexes()
        if hasattr(lst, "names"):
            return list(lst.names())
        if isinstance(lst, (list, tuple)):
            return list(lst)
        try:
            return list(lst)
        except Exception:
            pass
    except Exception:
        pass

    # modern client alternative: pc.db.index.list()
    try:
        if getattr(pc, "db", None) and getattr(pc.db, "index", None) and getattr(pc.db.index, "list", None):
            out = pc.db.index.list()
            # try extract names
            if isinstance(out, dict) and "names" in out:
                return list(out["names"])
            if hasattr(out, "names"):
                return list(out.names())
            try:
                return list(out)
            except Exception:
                pass
    except Exception:
        pass

    # fallback to classic pinecone module list_indexes
    try:
        import pinecone as pine
        return list(pine.list_indexes())
    except Exception:
        pass

    return []


def _create_index_best_effort(pc, name: str, dimension: int, metric: str = "cosine", spec_kwargs: dict | None = None):
    """
    Create an index using the available client API (best-effort).
    Returns True if creation was attempted/succeeded, False otherwise.
    """
    kwargs = {"name": name, "dimension": dimension, "metric": metric}
    if spec_kwargs:
        kwargs.update(spec_kwargs)

    # Try modern top-level create_index
    try:
        if hasattr(pc, "create_index"):
            pc.create_index(**kwargs)
            return True
    except Exception:
        pass

    # Try modern db.index.create
    try:
        if getattr(pc, "db", None) and getattr(pc.db, "index", None) and getattr(pc.db.index, "create", None):
            pc.db.index.create(**kwargs)
            return True
    except Exception:
        pass

    # Try legacy module create
    try:
        import pinecone as pine
        if hasattr(pine, "create_index"):
            pine.create_index(name=name, dimension=dimension,
                              metric=metric, **(spec_kwargs or {}))
            return True
    except Exception:
        pass

    return False


def create_index_if_not_exists(name: str, dimension: int, metric: str = "cosine", spec_kwargs: dict | None = None):
    """
    Create (or ensure) a Pinecone index with sanitized name. Returns the sanitized name.
    Works with both modern Pinecone client and classic pinecone module.
    """
    safe_name = sanitize_index_name(name)
    pc = get_pinecone_client()

    try:
        existing = _list_indexes_best_effort(pc)
        if safe_name in existing:
            return safe_name

        # Attempt creation
        created = _create_index_best_effort(
            pc, safe_name, dimension, metric, spec_kwargs)
        if not created:
            # If we couldn't call create, raise helpful error
            raise RuntimeError(
                "Could not create index using detected Pinecone client API. Check package version and permissions.")

        # Wait until index shows up (best-effort)
        for _ in range(60):
            existing = _list_indexes_best_effort(pc)
            if safe_name in existing:
                break
            time.sleep(1)

        # final check
        existing = _list_indexes_best_effort(pc)
        if safe_name not in existing:
            raise RuntimeError(
                f"Index {safe_name} not visible after creation attempt. Check PINECONE_ENV/API key/permissions and Pinecone console.")

        return safe_name

    except Exception as exc:
        raise RuntimeError(
            f"Failed ensuring index '{safe_name}': {exc}") from exc


def upsert_to_pinecone(pc, safe_index_name, vectors_to_upsert):
    """
    Try several client shapes to upsert vectors:
      1) modern client db.index.upsert(name=..., vectors=...)
      2) modern client Index object: pc.Index(name).upsert(vectors=...)
      3) fallback to classic pinecone module
    Raises RuntimeError with clear message if none work.
    """
    # 1) modern db.index path
    try:
        if getattr(pc, "db", None) and getattr(pc.db, "index", None) and getattr(pc.db.index, "upsert", None):
            pc.db.index.upsert(name=safe_index_name, vectors=vectors_to_upsert)
            return
    except Exception:
        pass

    # 2) modern Index() path
    try:
        if hasattr(pc, "Index"):
            idx = pc.Index(safe_index_name)
            try:
                idx.upsert(vectors=vectors_to_upsert)
            except TypeError:
                # some older shapes might expect positional arg
                idx.upsert(vectors_to_upsert)
            return
    except Exception as exc:
        # If index not found, raise an actionable message
        msg = str(exc)
        if "NotFound" in msg or "NOT_FOUND" in msg or "Resource" in msg or "not found" in msg.lower():
            raise RuntimeError(
                f"Pinecone index '{safe_index_name}' not found for this client. "
                f"Ensure the index exists in the Pinecone console and that PINECONE_API_KEY/PINECONE_ENV "
                f"point to the correct project/region. Original error: {exc}"
            ) from exc
        # otherwise continue to fallback
        pass

    # 3) classic module fallback
    try:
        import pinecone as pine
        try:
            pine.init(api_key=os.getenv("PINECONE_API_KEY"),
                      environment=os.getenv("PINECONE_ENV"))
        except Exception:
            pass

        # pine.Index(...)
        if hasattr(pine, "Index"):
            pine.Index(safe_index_name).upsert(vectors=vectors_to_upsert)
            return

        # Some classic interfaces may have module-level upsert helper
        if hasattr(pine, "upsert"):
            # signature may differ; attempt a couple common variants
            try:
                pine.upsert(index_name=safe_index_name,
                            vectors=vectors_to_upsert)
                return
            except TypeError:
                try:
                    pine.upsert(safe_index_name, vectors_to_upsert)
                    return
                except Exception:
                    pass
    except Exception:
        pass

    raise RuntimeError(
        "Failed to upsert to Pinecone: client API did not expose a supported upsert method. "
        "Please confirm your installed pinecone package version and credentials. "
        "Run `pip show pinecone-client` (or `pip show pinecone`) and check the Pinecone console to verify the index exists "
        "and your API key/region are correct."
    )


# ---- Main function: load, split, embed, upsert ----
def load_vectorstore(uploaded_files, index_name: str | None = None, embedding_model_name: str = "models/embedding-001"):
    """
    uploaded_files: iterable of FastAPI UploadFile (or any object with .filename and .file.read())
    Returns: sanitized index name used
    """
    index_name = index_name or PINECONE_INDEX_NAME

    safe_index_name = create_index_if_not_exists(
        index_name, dimension=EMBED_DIM, metric="cosine", spec_kwargs={"spec": None})

    # initialize client
    pc = get_pinecone_client()

    # embedding model
    embed_model = GoogleGenerativeAIEmbeddings(model=embedding_model_name)

    file_paths = []
    # 1. save uploaded files locally
    for file in uploaded_files:
        save_path = Path(UPLOAD_DIR) / file.filename
        with open(save_path, "wb") as f:
            f.write(file.file.read())
        file_paths.append(str(save_path))

    # 2. process each PDF
    for file_path in file_paths:
        loader = PyPDFLoader(file_path)
        documents = loader.load()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500, chunk_overlap=100)
        chunks = splitter.split_documents(documents)

        texts = [chunk.page_content for chunk in chunks]
        metadata = [chunk.metadata for chunk in chunks]
        ids = [f"{Path(file_path).stem}-{i}" for i in range(len(chunks))]

        if not texts:
            print(f"No text extracted from {file_path}; skipping.")
            continue

        # 3. embedding
        print(f"Embedding {len(texts)} chunks from {file_path}...")
        embedding_vectors = embed_model.embed_documents(texts)

        # 4. upsert to pinecone: prepare list of tuples (id, vector, metadata)
        to_upsert = list(zip(ids, embedding_vectors, metadata))

        print("Upserting embeddings...")
        # upsert in a single call; adjust batching if very large
        with tqdm(total=len(to_upsert), desc="Upserting to Pinecone") as progress:
            # delegate to robust upsert helper
            upsert_to_pinecone(pc, safe_index_name, to_upsert)
            progress.update(len(to_upsert))

        print(f"Upload complete for {file_path}")

    return safe_index_name
