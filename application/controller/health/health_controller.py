from fastapi import APIRouter

router = APIRouter(prefix="/health", tags=["health"])

@router.get("/", tags=["health"])
async def health():
    """Health check endpoint"""
    return {"status": "ok"}
