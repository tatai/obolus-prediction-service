import uvicorn
from config.settings import HOST, PORT, RELOAD, LOG_LEVEL

if __name__ == "__main__":
    # Configure uvicorn to use our logging level
    log_level = LOG_LEVEL.lower()

    uvicorn.run(
        "application.app:app",
        host=HOST,
        port=PORT,
        reload=RELOAD,
        log_level=log_level,
        access_log=True
    )