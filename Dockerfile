FROM python:3.11-slim

WORKDIR /app

# 安装系统依赖（insightface C 扩展编译与 OpenCV 运行库）。
# 注意：官方 python:3.11-slim 已自带 /usr/local/include/python3.11 头文件，
# 不要再装发行版的 python3-dev（Debian trixie 会连带拉入一整套 Python 3.13 工具链）。
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    build-essential \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

# 复制依赖文件并安装（CPU 版 onnxruntime）
COPY requirements-base.txt requirements.txt ./
# insightface 0.7.3 只提供 sdist，需用 numpy<2 + Cython<3 在非隔离环境下编译，
# 避免 pip 构建隔离自动拉取 numpy 2 / Cython 3 造成编译失败或 ABI 不兼容。
RUN pip install --no-cache-dir "numpy>=1.24,<2" "Cython<3" "setuptools>=65,<76" "wheel" \
    && pip install --no-cache-dir --no-build-isolation "insightface==0.7.3" \
    && pip install --no-cache-dir -r requirements.txt

# 复制应用代码（.dockerignore 已排除本地 venv、.env、数据库与测试缓存）
COPY . .

# 以固定 UID/GID 非 root 运行；模型缓存放在 HOME/.insightface（Compose 挂载命名卷持久化）
RUN groupadd --gid 10001 app \
    && useradd --uid 10001 --gid app --no-create-home --home-dir /app --shell /usr/sbin/nologin app \
    && mkdir -p /app/uploads /app/logs /app/import /app/data /app/.insightface \
    && chown -R 10001:10001 /app

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    LANG=C.UTF-8 \
    HOME=/app

USER 10001:10001

EXPOSE 8000

# 健康检查：/health 会实际执行 SELECT 1 验证数据库连接（urlopen 遇到 4xx/5xx 直接抛异常退出非 0）
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD ["python", "-c", "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.environ.get('PORT', '8000') + '/health', timeout=5).read()"]

CMD ["python", "startup.py"]
