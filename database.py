import os
from sqlalchemy import MetaData, create_engine
from sqlalchemy.orm import sessionmaker, declarative_base

# ============================================
# 1. 数据库连接 URL
# ============================================
# - Docker 部署：docker-compose.yml 注入 postgresql+psycopg://... 指向 postgres 容器
# - 本地开发 / pytest：不设置时回退到 SQLite 文件
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./fastapi_learn.db")


def engine_kwargs(url: str) -> dict:
    """按数据库类型返回 create_engine 的参数。

    SQLite 和 PostgreSQL 需要的参数不同，不能混用：
    - check_same_thread 是 sqlite3 驱动专有的参数，传给 psycopg 会在建立连接时报
      invalid connection option。
    - PostgreSQL 是网络服务，连接可能被服务端或中间网络断开，所以需要
      pool_pre_ping（每次从连接池取连接前先 ping 一下）和连接池大小配置。
    """
    if url.startswith("sqlite"):
        # FastAPI 的同步路由跑在线程池里，同一个连接可能被不同线程使用，
        # sqlite3 默认禁止这种用法，所以要关掉检查
        return {"connect_args": {"check_same_thread": False}}
    return {
        "pool_pre_ping": True,
        "pool_size": int(os.getenv("DB_POOL_SIZE", "5")),
        "max_overflow": int(os.getenv("DB_MAX_OVERFLOW", "10")),
    }


# ============================================
# 2. 创建数据库引擎
# ============================================
engine = create_engine(DATABASE_URL, **engine_kwargs(DATABASE_URL))

# ============================================
# 3. 创建会话工厂
# ============================================
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

# ============================================
# 4. 创建模型基类
# ============================================
# 约束和索引的命名规则：不指定时由数据库自动起名，各数据库起的名字不同，
# Alembic 迁移里要删改某个约束时就找不到它。固定规则后，名字可预测、可写进迁移脚本。
NAMING_CONVENTION = {
    "ix": "ix_%(table_name)s_%(column_0_N_name)s",
    "uq": "uq_%(table_name)s_%(column_0_N_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}

Base = declarative_base(metadata=MetaData(naming_convention=NAMING_CONVENTION))

# ============================================
# 5. 数据库会话依赖
# ============================================
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
