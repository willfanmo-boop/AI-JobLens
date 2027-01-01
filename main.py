import asyncio
import logging
from contextlib import asynccontextmanager, suppress

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from starlette.responses import RedirectResponse

from api.middleware import REQUEST_ID_HEADER, RequestLoggingMiddleware
from api.routes.auth import router as auth_router
from api.routes.chat import router as chat_router
from api.routes.jobs import router as jobs_router
from api.routes.resume import router as resume_router
from core.embedding import load_embedder_from_env
from core.fetch_run import FetchRunner, run_on_schedule
from core.graph import build_default_chat_graph
from core.logging_config import configure_logging
from core.storage import get_storage
from core.vectorstore.milvus import ensure_collections, get_client
from core.watched_search_config import load_watched_search_config
from db.crud import MySqlFetchRunStore
from db.models import Base
from db.session import engine

configure_logging()
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # An invalid Watched Search config fails startup before any service is touched.
    app.state.watched_search_config = load_watched_search_config()
    logger.info("Watched Search config ready: %d Watched Searches.",
                len(app.state.watched_search_config.watched_searches))

    logger.info("Creating database tables if they don't exist...")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    logger.info("Database ready.")

    # Milvus and BGE-M3 are required infrastructure: fail fast if unavailable.
    milvus = get_client()
    await asyncio.to_thread(ensure_collections, milvus)
    app.state.milvus = milvus
    logger.info("Milvus ready.")

    # Loaded once and shared by all requests (keep uvicorn at 1 worker).
    app.state.embedder = await asyncio.to_thread(load_embedder_from_env)
    app.state.storage = get_storage()  # MinIO; the bucket is created on first use
    app.state.chat_graph = build_default_chat_graph()  # compiled once, shared by all requests
    # one per process: it holds the single in-flight Fetch Run, scheduled or manual (POST /jobs/fetch)
    app.state.fetch_runner = FetchRunner(app.state.watched_search_config, MySqlFetchRunStore(),
                                         app.state.embedder, milvus)
    # every 30 min a Fetch Run fetches the Watched Searches that are due, while the app runs (#32, #41)
    scheduler = asyncio.create_task(run_on_schedule(app.state.fetch_runner))

    yield
    logger.info("Shutting down.")
    scheduler.cancel()
    with suppress(asyncio.CancelledError):
        await scheduler
    milvus.close()


app = FastAPI(
    title="AI Job Platform",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=[REQUEST_ID_HEADER],
)
# Added last so it is outermost: the request id is set before CORS and the routes run.
app.add_middleware(RequestLoggingMiddleware)

app.include_router(chat_router)
app.include_router(jobs_router)
app.include_router(resume_router)
app.include_router(auth_router)

@app.get("/")
async def root():
    return RedirectResponse(url="/app/chat.html")

@app.get("/health")
async def health():
    return {"status": "ok", "message": "AI Job Platform API is running"}

app.mount("/app",StaticFiles(directory="frontend",html=True), name="frontend")
