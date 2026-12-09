"""Web API and page: ask the docs, or upload your own versioned documents and ask those.

Run it with ``rag serve`` (needs the ``api`` extra), then open http://127.0.0.1:8000.

Two collections, kept in separate indexes:

- ``docs``: the measured Kubernetes index (``RAG_STORE``), version-aware as everywhere else:
  a release named in the question, or the release picker, decides what is searched.
- ``uploads``: files the user uploads (``RAG_UPLOADS_STORE``), each under a version label.
  Uploaded text is untrusted, so it never enters the measured index.

An answer comes back in one of three states, so the page can say why there is no answer
instead of a bare "I don't know":

- ``answered``: text with ``[n]`` citations that map to the returned sources;
- ``not_covered``: the model abstained; the closest pages searched are returned;
- ``version_not_indexed``: the question names only releases that are not indexed, so
  the model is not called at all.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from rag.answer import KUBERNETES, UPLOADED, Answer, Answerer, Source
from rag.embed import Embedder
from rag.ingest.uploads import (
    MAX_FILE_BYTES,
    MAX_FILES,
    UploadError,
    add_documents,
    check_label,
    delete_uploads,
    list_uploads,
    parse_upload,
)
from rag.llm import LLM, LLMError
from rag.retrieval import (
    BM25Retriever,
    DenseRetriever,
    HybridRetriever,
    Retriever,
    VersionAwareRetriever,
)
from rag.store.base import VectorStore
from rag.versions import is_release, unindexed_versions

WEB_DIR = Path(__file__).parent / "web"
Collection = Literal["docs", "uploads"]

SECURITY_HEADERS = {
    # Scripts and styles only from this server: answer text and uploaded text are data.
    "Content-Security-Policy": (
        "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
        "connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'"
    ),
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
}


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    collection: Collection = "docs"
    version: str | None = Field(default=None, max_length=40)


class SourceOut(BaseModel):
    number: int
    title: str
    section: str
    version: str
    url: str  # https for docs; "upload:<file>#page-3" for uploads
    cited: bool


class AskResponse(BaseModel):
    status: Literal["answered", "not_covered", "version_not_indexed"]
    answer: str  # the model's text; for the other states, a message for the user
    message: str  # one line explaining the state ("" when answered)
    searched: list[str]  # releases or labels searched
    sources: list[SourceOut]  # every source the model saw, in [n] order
    model: str
    latency_ms: float
    retrieval_ms: float = 0.0
    generation_ms: float = 0.0
    cost: float = 0.0  # as reported by the LLM server; 0 when it does not report one


class Engine:
    """Stores, the embedding model (loaded on first use) and the LLM, shared by requests."""

    def __init__(
        self,
        docs_store: VectorStore,
        uploads_store: VectorStore,
        embedder: Callable[[], Embedder],
        llm: LLM,
        *,
        docs_name: str = "Kubernetes docs",
        default_version: str | None = None,
        max_sources: int = 5,
        max_chars: int = 9000,
        max_tokens: int = 400,
        chunk_max_chars: int = 2000,
        cost_unit: str = "",
    ) -> None:
        self.stores: dict[str, VectorStore] = {"docs": docs_store, "uploads": uploads_store}
        self.locks = {"docs": threading.Lock(), "uploads": threading.Lock()}
        self._embedder_fn = embedder
        self._embedder: Embedder | None = None
        self._embedder_lock = threading.Lock()
        self.llm = llm
        self.docs_name = docs_name
        self.default_version = default_version
        self.max_sources = max_sources
        self.max_chars = max_chars
        self.max_tokens = max_tokens
        self.chunk_max_chars = chunk_max_chars
        self.cost_unit = cost_unit

    @property
    def embedder(self) -> Embedder:
        with self._embedder_lock:
            if self._embedder is None:
                self._embedder = self._embedder_fn()
            return self._embedder

    @property
    def model(self) -> str:
        return str(getattr(self.llm, "model", self.llm.name))

    def retriever(self, collection: str) -> Retriever:
        store = self.stores[collection]
        hybrid = HybridRetriever([DenseRetriever(self.embedder, store), BM25Retriever(store)])
        versions = store.versions()
        if collection == "docs" and versions and all(is_release(v) for v in versions):
            return VersionAwareRetriever(hybrid, versions, self.default_version)
        return hybrid

    def ask(self, req: AskRequest) -> AskResponse:
        start = time.perf_counter()
        collection = req.collection
        with self.locks[collection]:
            versions = self.stores[collection].versions()
        if not versions:
            what = "documents uploaded" if collection == "uploads" else "docs indexed"
            raise HTTPException(400, f"No {what} yet.")
        if req.version and req.version not in versions:
            raise HTTPException(400, f"Unknown version {req.version!r}; have: {versions}")

        if collection == "docs" and not req.version:
            missing = unindexed_versions(req.question, versions)
            if missing:
                have = versions[0] if len(versions) == 1 else f"{versions[0]}–{versions[-1]}"
                names = ", ".join(missing)
                message = (
                    f"Release {names} isn't indexed. These docs cover {have}: ask about one "
                    "of those, or pick a release."
                )
                return AskResponse(
                    status="version_not_indexed",
                    answer=message,
                    message=message,
                    searched=[],
                    sources=[],
                    model=self.model,
                    latency_ms=round((time.perf_counter() - start) * 1000, 1),
                )

        retriever = self.retriever(collection)
        if isinstance(retriever, VersionAwareRetriever):
            searched = retriever.resolve(req.question, req.version)
        else:
            searched = [req.version] if req.version else versions
        answerer = Answerer(
            retriever,
            self.llm,
            max_sources=self.max_sources,
            max_chars=self.max_chars,
            max_tokens=self.max_tokens,
            subject=KUBERNETES if collection == "docs" else UPLOADED,
        )
        try:
            with self.locks[collection]:
                answer = answerer.answer(req.question, version=req.version)
        except LLMError as exc:
            raise HTTPException(502, f"The language model did not answer: {exc}") from exc
        return self._response(answer, collection, searched, start)

    def _response(
        self, answer: Answer, collection: str, searched: list[str], start: float
    ) -> AskResponse:
        cited = {s.number for s in answer.citations}

        def out(s: Source) -> SourceOut:
            return SourceOut(
                number=s.number,
                title=s.title,
                section=s.section,
                version=s.version,
                url=s.url,
                cited=s.number in cited,
            )

        message = ""
        if answer.abstained:
            where = (
                f"{self.docs_name} {', '.join(searched)}"
                if collection == "docs"
                else f"your documents ({', '.join(searched)})"
            )
            message = f"Not covered in the {where} I searched."
            if answer.sources:
                message += " The closest pages are listed below."
        return AskResponse(
            status="not_covered" if answer.abstained else "answered",
            answer=answer.text,
            message=message,
            searched=searched,
            sources=[out(s) for s in answer.sources],
            model=self.model,
            latency_ms=round((time.perf_counter() - start) * 1000, 1),
            retrieval_ms=answer.retrieval_ms,
            generation_ms=answer.generation_ms,
            cost=answer.cost,
        )


def create_app(engine: Engine) -> FastAPI:
    app = FastAPI(title="VersionCite", docs_url="/api/docs", redoc_url=None)

    @app.middleware("http")
    async def security_headers(request: Request, call_next):  # noqa: ANN202
        response: Response = await call_next(request)
        response.headers.update(SECURITY_HEADERS)
        return response

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html")

    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")

    @app.get("/api/info")
    def info() -> dict:
        with engine.locks["docs"]:
            docs_versions = engine.stores["docs"].versions()
        with engine.locks["uploads"]:
            uploads = list_uploads(engine.stores["uploads"])
        return {
            "model": engine.model,
            "cost_unit": engine.cost_unit,
            "docs": {"name": engine.docs_name, "versions": docs_versions},
            "uploads": uploads,
            "limits": {"max_files": MAX_FILES, "max_file_mb": MAX_FILE_BYTES // (1024 * 1024)},
        }

    @app.post("/api/ask")
    def ask(req: AskRequest) -> AskResponse:
        return engine.ask(req)

    @app.post("/api/upload")
    async def upload(
        files: list[UploadFile] = File(...),  # noqa: B008 - FastAPI's declaration style
        label: str = Form(...),
    ) -> dict:
        try:
            label = check_label(label)
        except UploadError as exc:
            raise HTTPException(400, str(exc)) from exc
        if len(files) > MAX_FILES:
            raise HTTPException(400, f"At most {MAX_FILES} files per upload.")
        results: list[dict] = []
        docs = []
        for f in files:
            name = f.filename or "document"
            data = await f.read(MAX_FILE_BYTES + 1)
            try:
                doc = parse_upload(name, data, label)
            except UploadError as exc:
                results.append({"filename": name, "error": str(exc)})
                continue
            docs.append(doc)
            results.append({"filename": name, "doc": doc.doc_id.removeprefix("uploads/")})

        def index_all() -> list[int]:
            with engine.locks["uploads"]:
                return add_documents(
                    docs, engine.embedder, engine.stores["uploads"], engine.chunk_max_chars
                )

        counts = await run_in_threadpool(index_all) if docs else []
        ok = iter(counts)
        for r in results:
            if "error" not in r:
                r["chunks"] = next(ok)
        return {"label": label, "results": results}

    @app.delete("/api/uploads/{label}")
    def delete_label(label: str, doc: str | None = None) -> dict:
        with engine.locks["uploads"]:
            removed = delete_uploads(engine.stores["uploads"], label, doc)
        if not removed:
            raise HTTPException(404, "Nothing to delete.")
        return {"removed_chunks": removed}

    return app


def app_from_settings() -> FastAPI:
    """The app as ``rag serve`` runs it: stores, embedder and LLM from settings."""
    from rag.config import get_settings
    from rag.embed import get_embedder
    from rag.llm import get_llm
    from rag.store import make_store

    settings = get_settings()
    engine = Engine(
        make_store(settings.store, settings.database_url),
        make_store(settings.uploads_store, settings.database_url),
        lambda: get_embedder(settings.embedder),
        get_llm(
            settings.llm_base_url, settings.llm_model, settings.llm_api_key, settings.llm_timeout
        ),
        default_version=settings.default_version or None,
        max_sources=settings.answer_sources,
        max_chars=settings.answer_max_chars,
        max_tokens=settings.answer_max_tokens,
        chunk_max_chars=settings.chunk_max_chars,
        cost_unit=settings.cost_unit,
    )
    return create_app(engine)
