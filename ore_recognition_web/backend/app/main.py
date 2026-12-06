"""识矿乐园 FastAPI 入口。"""
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from sqlalchemy import inspect, text

from .config import CORS_ORIGINS, DEFAULT_CLASS_NAMES, UPLOAD_DIR
from .database import Base, SessionLocal, engine
from .routers import admin, auth, model_info, ores, predict, quiz, records
from .seed import seed_admin, seed_ore_cards
from .services.model_service import model_service


def ensure_schema() -> None:
    """给已有 SQLite/MySQL 数据库补新增列（create_all 不会改旧表）。"""
    inspector = inspect(engine)
    migrations = {
        "recognition_records": [
            ("model_id", "VARCHAR(30) DEFAULT 'resnet50_v2'"),
        ],
        "ore_cards": [
            ("identification", "TEXT"),
            ("confusable", "TEXT"),
        ],
    }
    with engine.begin() as conn:
        for table, columns in migrations.items():
            if not inspector.has_table(table):
                continue
            existing = {c["name"] for c in inspector.get_columns(table)}
            for name, ddl in columns:
                if name in existing:
                    continue
                try:
                    conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {name} {ddl}"))
                    print(f"[db] 已添加列 {table}.{name}")
                except Exception as exc:  # noqa: BLE001
                    print(f"[db] 添加列失败 {table}.{name}: {exc}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    Base.metadata.create_all(bind=engine)
    ensure_schema()
    with SessionLocal() as db:
        seed_ore_cards(db)
        seed_admin(db)
    yield


app = FastAPI(title="识矿乐园 API", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# /media/uploads/xxx.jpg -> backend/media/uploads/xxx.jpg
app.mount("/media", StaticFiles(directory=UPLOAD_DIR.parent), name="media")

app.include_router(auth.router)
app.include_router(model_info.router)
app.include_router(ores.router)
app.include_router(predict.router)
app.include_router(quiz.router)
app.include_router(records.router)
app.include_router(admin.router)


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "model_ready": model_service.ready,
        "class_names": model_service.class_names or DEFAULT_CLASS_NAMES,
        "model_error": model_service.error,
        "img_size": model_service.img_size,
        "tta": model_service.use_tta,
    }
