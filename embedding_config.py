"""
embedding_config.py

embedding 模型的配置，在线服务（rag_core.py）和离线评估（evaluation/）共用，保证两边口径一致。
单独成文件，是因为 rag_core 一被 import 就会连接 Chroma 服务，离线评估不能依赖它。
"""

EMBED_MODEL_NAME = "BAAI/bge-small-zh-v1.5"

# BGE 模型的查询指令前缀（仅查询用，文档不加）
QUERY_INSTRUCTION = "为这个句子生成表示以用于检索相关文章："
