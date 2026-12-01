"""Wraps the API app and serves the web page at /."""
from pathlib import Path
from fastapi.responses import FileResponse
from .api import create_app as _create_app

_INDEX = Path(__file__).resolve().parent.parent / "web" / "index.html"

def create_app():
    app = _create_app()

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(_INDEX)

    return app
