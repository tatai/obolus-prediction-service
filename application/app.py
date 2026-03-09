import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware

from application.controller.health.health_controller import router as health_router
from application.controller.model.model_controller import router as model_router
from application.controller.transaction.transaction_controller import router as transaction_router
from application.exceptions import validation_exception_handler
from config.logging_config import setup_logging
from config.settings import LOG_LEVEL

# Configure logging at module level (before app creation)
setup_logging(LOG_LEVEL)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan event handler for startup and shutdown"""
    # Startup
    logger.info("Starting up application...")
    # model_loader.load()
    logger.info("Application ready")
    yield
    # Shutdown (if needed)
    logger.info("Shutting down application...")


app = FastAPI(
    title="Transaction ML Service",
    description="Machine Learning service for transaction normalization and categorization",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan
)

# CORS configuration (adjust origins for your Java app in production)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.add_exception_handler(RequestValidationError, validation_exception_handler)
app.include_router(health_router)
app.include_router(transaction_router)
app.include_router(model_router)
