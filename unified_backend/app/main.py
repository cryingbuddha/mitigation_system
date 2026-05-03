"""
FastAPI Application Entry Point
================================

Real-Time Deepfake Voice Detection API

This is the main FastAPI application that provides:
- REST API for audio file analysis
- WebSocket for real-time streaming detection
- Health checks and monitoring endpoints

Usage:
------
    uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

Production:
-----------
    uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 4
"""

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from contextlib import asynccontextmanager
import time
import logging

from .config import settings
from .api.routes import router as api_router
from .api.websocket import router as ws_router
from .utils.logging_config import setup_logging
from .ml.inference import InferenceEngine

# Setup logging
setup_logging(
    level="DEBUG" if settings.server.DEBUG else "INFO",
    log_file=str(settings.paths.logs_dir / "app.log")
)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan manager.
    
    Handles startup and shutdown events.
    """
    # Startup
    logger.info("=" * 60)
    logger.info("Starting Deepfake Voice Detection API")
    logger.info("=" * 60)
    logger.info(f"Environment: {settings.ENV}")
    logger.info(f"Debug mode: {settings.server.DEBUG}")
    logger.info(f"Device: {settings.inference.DEVICE}")
    
    # Pre-load model for faster first request
    try:
        logger.info("Pre-loading model...")
        engine = InferenceEngine()
        _ = engine.model  # Trigger lazy loading
        logger.info("Model loaded successfully")
    except Exception as e:
        logger.warning(f"Model pre-loading failed: {e}")
        logger.warning("Model will be loaded on first request")
    
    logger.info("API is ready to accept requests")
    logger.info("=" * 60)
    
    yield
    
    # Shutdown
    logger.info("Shutting down...")
    
    # Clean up model
    try:
        engine = InferenceEngine()
        engine.unload_model()
    except:
        pass
    
    logger.info("Shutdown complete")


# Create FastAPI application
app = FastAPI(
    title="Deepfake Voice Detection API",
    description="""
    Real-time deepfake voice detection using Wav2Vec2.
    
    ## Features
    
    - **File Upload**: Analyze audio files for deepfake detection
    - **Real-time Streaming**: WebSocket-based live audio analysis
    - **Low Latency**: <400ms inference time on CPU
    
    ## Supported Formats
    
    WAV, MP3, FLAC, OGG (16kHz recommended)
    
    ## Endpoints
    
    - `POST /api/detect` - Analyze uploaded audio file
    - `POST /api/detect/quick` - Quick analysis for short clips
    - `WS /ws/stream` - Real-time streaming detection
    - `GET /api/health` - Health check
    """,
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan
)


# ========================
# Middleware
# ========================

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.server.CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Request timing middleware
@app.middleware("http")
async def add_timing_header(request: Request, call_next):
    """Add X-Process-Time header to all responses."""
    start_time = time.time()
    response = await call_next(request)
    process_time = time.time() - start_time
    response.headers["X-Process-Time"] = f"{process_time:.4f}"
    return response


# Request logging middleware
@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Log all incoming requests."""
    logger.debug(f"{request.method} {request.url.path}")
    response = await call_next(request)
    logger.debug(f"{request.method} {request.url.path} → {response.status_code}")
    return response


# ========================
# Exception Handlers
# ========================

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Handle all unhandled exceptions."""
    logger.error(f"Unhandled exception: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal server error",
            "detail": str(exc) if settings.server.DEBUG else "An error occurred"
        }
    )


# ========================
# Routes
# ========================

# Include API routes
app.include_router(api_router)
app.include_router(ws_router)


# Root endpoint
@app.get("/", tags=["root"])
async def root():
    """
    Root endpoint.
    
    Returns basic API information and links to documentation.
    """
    return {
        "name": "Deepfake Voice Detection API",
        "version": "1.0.0",
        "status": "running",
        "docs": {
            "swagger": "/docs",
            "redoc": "/redoc"
        },
        "endpoints": {
            "health": "/api/health",
            "detect": "/api/detect",
            "websocket": "/ws/stream"
        }
    }


# ========================
# Development Server
# ========================

if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "app.main:app",
        host=settings.server.HOST,
        port=settings.server.PORT,
        reload=settings.server.DEBUG,
        log_level="debug" if settings.server.DEBUG else "info"
    )
