import os
from pathlib import Path

from sqlalchemy import create_engine, event
from sqlalchemy.orm import declarative_base, sessionmaker

from runtime_config import get_app_mode

APP_MODE = get_app_mode()
SQLITE_DB_PATH = os.getenv("SQLITE_DB_PATH") or "local.db"


def _default_database_url() -> str:
    if APP_MODE in {"demo", "local"}:
        return f"sqlite:///{SQLITE_DB_PATH}"
    if APP_MODE == "external":
        raise RuntimeError("APP_MODE=external requires DATABASE_URL to be set.")
    raise RuntimeError("APP_MODE must be one of: demo, local, external.")


DATABASE_URL = os.getenv("DATABASE_URL") or _default_database_url()

connect_args = {}
if DATABASE_URL.startswith("sqlite"):
    connect_args["check_same_thread"] = False
    if DATABASE_URL.startswith("sqlite:///"):
        db_path = DATABASE_URL.removeprefix("sqlite:///")
        if db_path and db_path != ":memory:":
            Path(db_path).expanduser().parent.mkdir(parents=True, exist_ok=True)

engine = create_engine(DATABASE_URL, connect_args=connect_args)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


@event.listens_for(engine, "connect")
def _enable_pg_trgm(dbapi_connection, connection_record):
    """Ensure the pg_trgm extension exists for fuzzy search."""
    if engine.dialect.name != "postgresql":
        return
    with dbapi_connection.cursor() as cur:
        cur.execute("CREATE EXTENSION IF NOT EXISTS pg_trgm")
    dbapi_connection.commit()


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def initialize_database() -> None:
    Base.metadata.create_all(bind=engine)


def database_status() -> dict:
    status = {
        "connected": False,
        "dialect": engine.dialect.name,
        "url": engine.url.render_as_string(hide_password=True),
        "message": "not checked",
    }
    try:
        with engine.connect() as conn:
            conn.exec_driver_sql("SELECT 1")
        status["connected"] = True
        status["message"] = "ok"
    except Exception as exc:
        status["message"] = f"{type(exc).__name__}: {exc}"
    return status
