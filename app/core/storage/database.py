# app/core/storage/database.py
import os
import logging
import threading
import time
from contextlib import contextmanager
from typing import Callable, Dict, Optional, Set, Tuple, TypeVar
from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import sessionmaker
from .models import Base
from .constants import CACHE_CONFIG

logger = logging.getLogger(__name__)

T = TypeVar("T")

_registry_lock = threading.Lock()
_engines: Dict[str, Tuple[Engine, sessionmaker]] = {}
_engine_refcounts: Dict[str, int] = {}
_write_locks: Dict[str, threading.RLock] = {}
_initialized_paths: Set[str] = set()


def _normalize_db_path(db_path: str) -> str:
    return os.path.normcase(os.path.abspath(db_path))


def get_db_write_lock(db_path: str) -> threading.RLock:
    """Return a shared per-database RLock to serialize SQLite writers across threads."""
    norm_path = _normalize_db_path(db_path)
    with _registry_lock:
        lock = _write_locks.get(norm_path)
        if lock is None:
            lock = threading.RLock()
            _write_locks[norm_path] = lock
        return lock


def _is_locked_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return "locked" in msg or "busy" in msg


class DatabaseManager:
    """数据库管理类，负责数据库连接和会话管理"""

    def __init__(self, app_data_path: str):
        self.db_path = os.path.join(app_data_path, CACHE_CONFIG["db_filename"])
        self.db_url = f"sqlite:///{self.db_path}"
        self.write_lock = get_db_write_lock(self.db_path)
        self._engine: Optional[Engine] = None
        self._session_maker: Optional[sessionmaker] = None
        self._registered_path: Optional[str] = None
        self.init_db()

    def init_db(self):
        """初始化数据库连接和表结构"""
        norm_path = _normalize_db_path(self.db_path)
        try:
            os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
            with _registry_lock:
                entry = _engines.get(norm_path)
                if entry is None:
                    engine = create_engine(
                        self.db_url,
                        connect_args={"check_same_thread": False, "timeout": 30},
                        pool_pre_ping=True,
                        pool_size=5,
                        max_overflow=10,
                        pool_recycle=3600,
                    )

                    @event.listens_for(engine, "connect")
                    def _configure_sqlite(dbapi_connection, _connection_record):
                        cursor = dbapi_connection.cursor()
                        try:
                            cursor.execute("PRAGMA journal_mode=WAL")
                            cursor.execute("PRAGMA synchronous=NORMAL")
                            cursor.execute("PRAGMA busy_timeout=30000")
                        finally:
                            cursor.close()

                    session_maker = sessionmaker(bind=engine)
                    entry = (engine, session_maker)
                    _engines[norm_path] = entry
                    _engine_refcounts[norm_path] = 0

                self._engine, self._session_maker = entry
                if self._registered_path != norm_path:
                    _engine_refcounts[norm_path] = _engine_refcounts.get(norm_path, 0) + 1
                    self._registered_path = norm_path
                needs_create = norm_path not in _initialized_paths

            if needs_create:
                with self.write_lock:
                    with _registry_lock:
                        still_needs_create = norm_path not in _initialized_paths
                    if still_needs_create:
                        for attempt in range(5):
                            try:
                                Base.metadata.create_all(self._engine)
                                with _registry_lock:
                                    _initialized_paths.add(norm_path)
                                break
                            except OperationalError as e:
                                if _is_locked_error(e) and attempt < 4:
                                    time.sleep(0.1 * (2 ** attempt))
                                    continue
                                raise
            # logger.info(f"Database initialized at {self.db_path}")
        except Exception as e:
            logger.error(f"Failed to initialize database: {str(e)}")
            raise

    def execute_write_with_retry(self, fn: Callable[[], T], max_retries: int = 5) -> T:
        """Serialize SQLite write operations per database and retry on lock/busy errors."""
        with self.write_lock:
            for attempt in range(max_retries + 1):
                try:
                    return fn()
                except OperationalError as e:
                    if _is_locked_error(e) and attempt < max_retries:
                        time.sleep(0.1 * (2 ** attempt))
                        continue
                    raise

    def close(self):
        """关闭数据库连接"""
        engine_to_dispose: Optional[Engine] = None
        with _registry_lock:
            reg_path = self._registered_path
            if reg_path is not None:
                count = _engine_refcounts.get(reg_path, 0) - 1
                if count <= 0:
                    _engine_refcounts.pop(reg_path, None)
                    entry = _engines.pop(reg_path, None)
                    _initialized_paths.discard(reg_path)
                    if entry is not None:
                        engine_to_dispose = entry[0]
                else:
                    _engine_refcounts[reg_path] = count
                self._registered_path = None
            elif self._engine is not None:
                engine_to_dispose = self._engine
            self._engine = None
            self._session_maker = None

        if engine_to_dispose is not None:
            engine_to_dispose.dispose()

    @contextmanager
    def get_session(self):
        """获取数据库会话的上下文管理器"""
        if not self._engine or not self._session_maker:
            self.init_db()

        session = self._session_maker()
        try:
            yield session
            session.commit()
        except Exception as e:
            session.rollback()
            logger.error(f"Database session error: {str(e)}")
            raise
        finally:
            session.close()
