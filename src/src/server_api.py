import argparse
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import JSONResponse
import uvicorn

from db_store import init_db
from frame_stream import latest_counts, latest_rows


def build_app(db_path: str) -> FastAPI:
    init_db(db_path)
    app = FastAPI(title="Radar Backend API", version="1.0.0")

    @app.get("/health")
    def health():
        counts = latest_counts(db_path)
        return {"ok": True, "db_path": db_path, "counts": counts}

    @app.get("/frames/counts")
    def frames_counts():
        return latest_counts(db_path)

    @app.get("/frames/raw/latest")
    def frames_raw_latest(limit_per_node: int = 5):
        return latest_rows(db_path, limit_per_node=limit_per_node)

    @app.get("/")
    def root():
        return JSONResponse(
            {
                "service": "radar-backend-api",
                "endpoints": ["/health", "/frames/counts", "/frames/raw/latest"],
            }
        )

    return app


def main():
    ap = argparse.ArgumentParser(description="Radar backend REST API")
    ap.add_argument("--db", default="radar.db")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()

    app = build_app(args.db)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
