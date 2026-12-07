"""
test_database_config.py

验证 database.engine_kwargs 按数据库类型给出正确的 create_engine 参数（缺陷 D25）：
SQLite 专用的 check_same_thread 不能传给 PostgreSQL。
"""

from database import engine_kwargs


def test_sqlite_gets_check_same_thread_only():
    kwargs = engine_kwargs("sqlite:///./x.db")
    assert kwargs == {"connect_args": {"check_same_thread": False}}


def test_postgres_never_gets_sqlite_only_arg():
    kwargs = engine_kwargs("postgresql+psycopg://u:p@localhost:5432/db")
    assert "connect_args" not in kwargs
    assert kwargs["pool_pre_ping"] is True


def test_postgres_pool_size_configurable(monkeypatch):
    monkeypatch.setenv("DB_POOL_SIZE", "12")
    monkeypatch.setenv("DB_MAX_OVERFLOW", "3")
    kwargs = engine_kwargs("postgresql+psycopg://u:p@localhost:5432/db")
    assert kwargs["pool_size"] == 12
    assert kwargs["max_overflow"] == 3
