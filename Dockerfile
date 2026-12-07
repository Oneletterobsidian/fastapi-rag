# 使用官方 Python 3.11 slim 镜像作为基础（体积比完整版小很多，适合生产部署）
FROM python:3.11-slim

# 设置容器内的工作目录，后续所有相对路径操作都基于这里
WORKDIR /app

# 安装系统级编译依赖
# 部分Python包（如cryptography、grpcio）在某些平台上需要编译，装了以防万一
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# 先只复制依赖清单，不复制代码
# 这样只要requirements.txt不变，Docker就能复用这一层的缓存，不用每次都重新装一遍依赖
COPY requirements.txt .

# 关键优化：单独先装CPU-only版本的torch
# 默认从PyPI装torch会连GPU（CUDA）版本一起装进来，体积能到几个GB
# 这个项目只用torch做embedding推理，不需要GPU，装CPU版本能大幅减小镜像体积
#
# 版本号必须从 requirements.txt 里读（D30）：原来这里没写版本，装的是 CPU 源上的最新版
# （实测是 2.15.0+cpu），和 requirements 里锁定的 torch==2.12.0 对不上，下一步 pip 就会从
# PyPI 重新装带 CUDA 的 2.12.0，连带十几个 nvidia-* 包，镜像实测 10.7 GB。
# 2.12.0+cpu 满足 ==2.12.0（本地版本标签 +cpu 不参与比较），下一步就不会再装 torch。
RUN pip install --no-cache-dir "$(grep '^torch==' requirements.txt)" --index-url https://download.pytorch.org/whl/cpu

# 再装其余依赖。因为torch已经装好且版本号匹配，这一步不会重复下载torch
RUN pip install --no-cache-dir -r requirements.txt

# 复制项目代码（放在依赖安装之后，代码改动不会导致依赖重新安装）
COPY . .

# 声明容器对外监听的端口
EXPOSE 8000

# 容器启动命令
# 注意：必须显式写 --host 0.0.0.0，不能依赖main.py里的127.0.0.1
# 因为0.0.0.0表示监听所有网络接口，外部（包括宿主机）才能访问到容器内的服务
# 而127.0.0.1只能被容器内部自己访问，端口映射也没用
# 先把数据库迁移到最新版本，再启动 API。
# 只有 api 容器执行迁移；worker 覆盖了 CMD，不会执行。
# 注意：将来如果 api 开多个副本，多个容器会同时迁移，需要改成单独的迁移任务。
CMD ["sh", "-c", "alembic upgrade head && uvicorn main:app --host 0.0.0.0 --port 8000"]
