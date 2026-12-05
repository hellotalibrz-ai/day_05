import uvicorn

from .config import validate_startup

if __name__ == "__main__":
    validate_startup()
    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, log_level="warning")
    
