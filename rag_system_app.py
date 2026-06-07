import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from rag_personal.api import app

if __name__ == "__main__":
    import uvicorn

    uvicorn.run("rag_system_app:app", host="127.0.0.1", port=8000, reload=True)
