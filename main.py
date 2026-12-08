"""
DataForge AI — FastAPI application entry point.
End-to-end agentic ML data preparation pipeline.
"""
import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from app.api.routes import router
from app.core.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)


def create_app() -> FastAPI:
    app = FastAPI(
        title=settings.APP_NAME,
        version=settings.APP_VERSION,
        description="""
## DataForge AI

End-to-end agentic ML data preparation pipeline.

Upload any dataset → 8 AI agents clean, engineer, and select features → 
Download ML-ready data with Python script and sklearn Pipeline.

### Workflow
1. `POST /api/v1/upload` — Upload your file
2. `POST /api/v1/configure` — Set options and start pipeline
3. `GET /api/v1/status/{job_id}` — Poll progress
4. `GET /api/v1/results/{job_id}` — Get results when complete
5. `GET /api/v1/download/{job_id}/{file}` — Download outputs

### Supported File Formats
CSV, Excel (.xlsx/.xls), JSON, SQL dump, Parquet, TSV, TXT
        """,
        docs_url="/docs",
        redoc_url="/redoc",
    )

    # ── CORS ───────────────────────────────────────────────
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],          # tighten in production
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ── Routes ─────────────────────────────────────────────
    app.include_router(router)

    # ── Create required directories on startup ─────────────
    os.makedirs(settings.UPLOAD_DIR, exist_ok=True)
    os.makedirs(settings.OUTPUT_DIR, exist_ok=True)

    return app


app = create_app()


# ── Health and info endpoints ──────────────────────────────

@app.get("/", tags=["Health"])
async def root():
    return {
        "app": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "status": "running",
        "docs": "/docs",
        "agents": [
            "SchemaAgent",
            "JoinAgent",
            "CleaningAgent",
            "FeatureEngineeringAgent",
            "FeatureSelectionAgent",
            "PreprocessingAgent",
            "OutputAgent",
            "QualityAuditorAgent",
        ],
        "supported_formats": [
            "csv", "xlsx", "xls", "json",
            "parquet", "tsv", "txt", "sql", "db"
        ],
    }


@app.get("/health", tags=["Health"])
async def health():
    return {"status": "healthy", "version": settings.APP_VERSION}


# ── Global exception handler ───────────────────────────────

@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    logger.error(f"[API] Unhandled exception: {exc}")
    return JSONResponse(
        status_code=500,
        content={"detail": str(exc), "type": type(exc).__name__},
    )


# ── Entry point ────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info",
    )