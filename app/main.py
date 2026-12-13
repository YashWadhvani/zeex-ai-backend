"""FastAPI application entrypoint for Zeex AI - AI-Powered Sales Coach."""

import logging
from contextlib import asynccontextmanager
from datetime import datetime, timezone

from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.api.supervisor import router as supervisor_router
from app.api.visits import router as visits_router
from app.core.config import get_settings
from app.core.exceptions import ZeexBaseError
from app.models.database import get_db, init_db
from app.models.schemas import APIResponse, ErrorDetail, ErrorResponse, HealthData

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize SQLite schema on application startup."""
    init_db()
    yield


def create_app() -> FastAPI:
    """Create and configure the FastAPI application instance."""
    settings = get_settings()

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=(
            "Backend REST API for Zeex AI - AI-Powered Sales Coach. "
            "Processes field-sales visit audio via Google Gemini, extracts structured "
            "conversation intelligence, evaluates a deterministic 10-point sales checklist, "
            "generates grounded coaching recommendations, and serves supervisor intelligence."
        ),
        lifespan=lifespan,
    )

    cors_origins = settings.cors_origins_list
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=False if cors_origins == ["*"] else True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(ZeexBaseError)
    async def zeex_error_handler(request: Request, exc: ZeexBaseError) -> JSONResponse:
        payload = ErrorResponse(
            success=False,
            error=ErrorDetail(
                code=exc.error_code,
                message=exc.message,
                details=exc.details,
            ),
        )
        return JSONResponse(status_code=exc.status_code, content=payload.model_dump())

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(
        request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        safe_errors = [
            {
                "loc": list(err.get("loc", [])),
                "msg": err.get("msg", "Invalid value"),
                "type": err.get("type", "validation_error"),
            }
            for err in exc.errors()
        ]
        payload = ErrorResponse(
            success=False,
            error=ErrorDetail(
                code="VALIDATION_ERROR",
                message="Request validation failed.",
                details=safe_errors,
            ),
        )
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content=payload.model_dump(),
        )

    @app.exception_handler(HTTPException)
    async def http_error_handler(request: Request, exc: HTTPException) -> JSONResponse:
        payload = ErrorResponse(
            success=False,
            error=ErrorDetail(
                code="HTTP_ERROR",
                message=str(exc.detail),
                details=None,
            ),
        )
        return JSONResponse(status_code=exc.status_code, content=payload.model_dump())

    @app.exception_handler(Exception)
    async def unhandled_error_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled exception on %s %s", request.method, request.url.path)
        payload = ErrorResponse(
            success=False,
            error=ErrorDetail(
                code="INTERNAL_SERVER_ERROR",
                message="An unexpected internal error occurred.",
                details=None,
            ),
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=payload.model_dump(),
        )

    @app.get("/", tags=["Health"], summary="API root welcome & quick links")
    def root() -> APIResponse[dict]:
        return APIResponse(
            success=True,
            message=f"{settings.app_name} is running.",
            data={
                "docs_url": "/docs",
                "redoc_url": "/redoc",
                "health_url": "/api/health",
            },
        )

    @app.get(
        "/api/health",
        response_model=APIResponse[HealthData],
        tags=["Health"],
        summary="Check backend health, database status, and Gemini configuration",
    )
    def health_check(db: Session = Depends(get_db)) -> APIResponse[HealthData]:
        db_status = "connected"
        try:
            db.execute(text("SELECT 1"))
        except Exception:
            logger.exception("Database health check failed")
            db_status = "error"

        is_groq_stt = settings.stt_provider == "groq"
        data = HealthData(
            status="healthy" if db_status == "connected" else "degraded",
            app_name=settings.app_name,
            version=settings.app_version,
            stt_provider=settings.stt_provider,
            stt_engine="groq-whisper" if is_groq_stt else "speech_recognition",
            stt_model=(
                settings.groq_stt_model
                if is_groq_stt
                else f"google_web_speech({settings.stt_language})"
            ),
            stt_language=settings.stt_language,
            llm_provider=settings.llm_provider,
            gemini_configured=settings.is_gemini_configured,
            gemini_model=settings.gemini_model,
            groq_configured=settings.is_groq_configured,
            groq_llm_model=settings.groq_llm_model,
            database_status=db_status,
            timestamp_utc=datetime.now(timezone.utc),
        )
        return APIResponse(success=True, message="Service is running.", data=data)

    app.include_router(visits_router)
    app.include_router(supervisor_router)

    return app


app = create_app()
