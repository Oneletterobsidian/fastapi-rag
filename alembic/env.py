"""
Alembic 运行环境。

- 连接串复用 database.py 的 DATABASE_URL（由环境变量决定，不写进 alembic.ini）。
- target_metadata 指向所有 ORM 模型，`alembic check` 会拿它和数据库的实际结构比对。
"""

from logging.config import fileConfig

from alembic import context
from sqlalchemy import engine_from_config, pool

import conversation  # noqa: F401  导入模型，让它们注册到 Base.metadata
import models  # noqa: F401
from database import DATABASE_URL, Base

config = context.config
# 测试可以通过 config.attributes["database_url"] 指向一个临时数据库；平时用 DATABASE_URL
DB_URL = config.attributes.get("database_url") or DATABASE_URL
config.set_main_option("sqlalchemy.url", DB_URL.replace("%", "%%"))

if config.config_file_name is not None and not config.attributes.get("skip_logging_config"):
    fileConfig(config.config_file_name)

target_metadata = Base.metadata

# SQLite 的 ALTER TABLE 能力很弱（改列、删约束都不支持），
# batch 模式会用「建新表 → 复制数据 → 换名」来模拟，只在 SQLite 上开启
IS_SQLITE = DB_URL.startswith("sqlite")


def run_migrations_offline() -> None:
    """离线模式：不连数据库，只把要执行的 SQL 打印出来（alembic upgrade head --sql）。"""
    context.configure(
        url=DB_URL,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        render_as_batch=IS_SQLITE,
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """在线模式：连上数据库执行迁移。"""
    connectable = engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )
    with connectable.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            render_as_batch=IS_SQLITE,
        )
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
