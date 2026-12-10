# ArcFace 人脸识别 API 服务

基于 ArcFace 深度学习模型的人脸识别 API 服务，支持人脸库管理、人脸搜索、人脸检测等功能。

## 功能特性

- 人脸库管理（创建、修改、删除、查询）
- 库成员管理（添加、修改、删除、分页查询）
- 人脸搜索（1:N 比对）
- 人脸检测与人脸关键点置信度检测
- 支持文件上传和 Base64 两种图片格式
- 支持 JSON 和 Form 两种请求格式
- API Key 鉴权（默认开启，未配置 `API_KEY` 时启动失败）
- 请求体与单文件大小限制（超限返回 413，不会把整个请求读入内存）
- 本地路径导入白名单（`IMPORT_DIRS`，目录外返回 403）
- 请求限流（`RATE_LIMIT_PER_MINUTE`，超限返回 429 与 `Retry-After`）
- 配置真正生效（`model.*`、`server.*`、`threshold.*`、`search.batch_size`）
- 1:N 搜索按批次读取特征（`SEARCH_BATCH_SIZE`），不再一次性加载整库
- Alembic 数据库迁移（`startup.py` 自动执行，旧库自动 stamp）

## 技术栈

- **后端框架**: FastAPI
- **人脸识别**: InsightFace (ArcFace)
- **数据库**: PostgreSQL / SQLite
- **模型**: buffalo_l (512维特征向量)

## 项目结构

```
ArcFaceDome_GPU/
├── main.py                 # FastAPI 主程序
├── database.py             # 数据库配置和模型
├── config_loader.py        # 配置加载器
├── face_service.py         # 人脸识别服务
├── face_recognition.py     # 本地识别演示脚本
├── startup.py              # 启动检查 + Alembic 迁移 + uvicorn 启动
├── alembic.ini             # Alembic 配置
├── migrations/             # Alembic 迁移脚本
├── requirements-base.txt   # 公共依赖（不含推理运行时）
├── requirements.txt        # CPU 依赖（base + onnxruntime）
├── requirements-gpu.txt    # GPU 依赖（base + onnxruntime-gpu）
├── requirements-dev.txt    # 测试依赖
├── Dockerfile              # CPU 镜像
├── Dockerfile.gpu          # GPU 镜像（CUDA 12.4 + onnxruntime-gpu）
├── docker-compose.yml      # 默认 Compose 配置
├── docker-compose.gpu.yml  # GPU Compose 配置
├── uploads/                # 上传文件目录
├── import/                 # by-path 接口默认允许读取的目录（需自行创建）
├── tests/                  # pytest 回归测试（不需要模型/GPU）
├── config.yaml             # 配置文件
└── README.md
```

## 配置文件说明

项目使用 `config.yaml` 配置文件，支持 SQLite 和 PostgreSQL 切换：

```yaml
# config.yaml
database:
  type: sqlite              # 数据库类型: sqlite / postgresql
  url: sqlite:///./face_recognition.db  # 数据库连接地址

server:                     # startup.py 读取；HOST / PORT / WORKERS / RELOAD 环境变量优先
  host: 0.0.0.0
  port: 8000
  workers: 4
  reload: false

model:
  name: buffalo_l
  det_size: [640, 640]
  allowed_modules: [detection, recognition]   # 只加载需要的子模型；留空则加载全部

# 判定阈值配置（search 与 compare 共用，>= 该值判定为同一人）
threshold:
  cosine_similarity: 0.5      # 余弦相似度阈值（主阈值）
  similarity_percent: 75      # 仅当 cosine_similarity 缺失时使用

search:
  batch_size: 1000            # 1:N 搜索每次读取的成员数；SEARCH_BATCH_SIZE 环境变量优先

upload:
  max_file_size: 10485760  # 10MB
  allowed_extensions: [jpg, jpeg, png, bmp]
  import_dirs: [import]   # by-path 接口白名单（相对项目根目录）；IMPORT_DIRS 环境变量优先
```

### 切换数据库

**使用 SQLite（默认）**:
```bash
export DATABASE_URL="sqlite:///./face_recognition.db"
```

**使用 PostgreSQL**:
```yaml
database:
  type: postgresql
  url: postgresql://user:password@localhost:5432/face_recognition
```

环境变量优先级高于配置文件：
```bash
export DATABASE_URL="postgresql://user:pass@localhost:5432/dbname"
```
 
默认数据库为 SQLite。若不设置 DATABASE_URL，系统将使用 sqlite:///./face_recognition.db。若要切换，请使用 DATABASE_URL 指定 PostgreSQL，或在 config.yaml 中将 database.type 设置为 postgresql，并配置 url。

## 快速开始

### 1. 环境准备

```bash
# 克隆项目
git clone <repo_url>
cd ArcFaceDome

# 创建虚拟环境
python -m venv venv
source venv/bin/activate  # macOS/Linux
# venv\Scripts\activate  # Windows

# 安装依赖（CPU 推理）
pip install -r requirements.txt

# 或 GPU 推理（需要 CUDA 12.x + cuDNN 9）
pip install -r requirements-gpu.txt
```

### 2. 配置数据库

编辑 `config.yaml` 切换数据库类型：

```bash
# 使用 SQLite（默认）
vim config.yaml
# 设置 database.type: sqlite

# 或使用 PostgreSQL  
vim config.yaml
# 设置 database.type: postgresql
# 设置 database.url: postgresql://user:pass@localhost:5432/dbname
```

也可使用环境变量覆盖：
```bash
export DATABASE_URL="postgresql://user:pass@localhost:5432/dbname"
```

### 3. 配置 API Key（必需）

鉴权默认开启，未设置 `API_KEY` 时服务启动会直接失败：

```bash
export API_KEY="$(openssl rand -hex 32)"
# 之后所有 /api/* 请求都要带： -H "X-API-Key: $API_KEY"
```

仅本地调试时可显式关闭鉴权：`export AUTH_REQUIRED=false`。

### 4. 启动服务

#### 本地 CPU 启动

```bash
# 推荐：环境检查 + Alembic 迁移后启动（读取 config.yaml 的 server.*，
# 以及 HOST / PORT / WORKERS / RELOAD 环境变量）
python startup.py

# 或直接用 uvicorn（需自行执行 alembic upgrade head）
uvicorn main:app --host 0.0.0.0 --port 8000
```

#### Docker Compose

```bash
# CPU/通用默认部署
docker compose up -d

# GPU 部署（需要 NVIDIA 运行时）
docker compose -f docker-compose.gpu.yml up -d
```

服务启动后访问：
- API 文档: http://localhost:8000/docs
- ReDoc:    http://localhost:8000/redoc

## API 接口

| 方法 | 路径 | 功能 |
|------|------|------|
| POST | `/api/libraries` | 创建人脸库 |
| GET | `/api/libraries` | 获取人脸库列表 |
| GET | `/api/libraries/{id}` | 获取人脸库详情 |
| PUT | `/api/libraries/{id}` | 修改人脸库 |
| DELETE | `/api/libraries/{id}` | 删除人脸库 |
| GET | `/api/libraries/{id}/members` | 分页查询库成员 |
| POST | `/api/libraries/{id}/members` | 添加库成员（文件上传）|
| POST | `/api/libraries/{id}/members/base64` | 添加库成员（Base64）|
| POST | `/api/libraries/{id}/members/by-path` | 添加库成员（文件路径）|
| PUT | `/api/libraries/{id}/members/{mid}` | 更新库成员 |
| DELETE | `/api/libraries/{id}/members/{mid}` | 删除库成员 |
| GET | `/api/libraries/{id}/members/by-record/{record_id}` | 根据record_id查询成员 |
| DELETE | `/api/libraries/{id}/members/by-record/{record_id}` | 根据record_id删除成员 |
| POST | `/api/search` | 人脸搜索（支持文件/Base64）|
| POST | `/api/search/json` | 人脸搜索（JSON格式）|
| POST | `/api/search/base64` | 人脸搜索（Base64格式）|
| POST | `/api/detect` | 人脸检测（文件上传）|
| POST | `/api/detect/base64` | 人脸检测（Base64格式）|
| POST | `/api/detect/confidence` | 人脸关键点置信度检测 |
| POST | `/api/detect/confidence/base64` | 人脸关键点置信度检测（Base64）|
| POST | `/api/compare` | 1:1 人脸比对（两个文件）|

> 除 `/` 与 `/health` 外，所有接口都需要请求头 `X-API-Key: <API_KEY>`。完整参数与错误码见 [API.md](API.md)。

## 请求示例

### 创建人脸库

```bash
curl -X POST "http://localhost:8000/api/libraries" \
  -H "X-API-Key: $API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"name": "员工库", "description": "公司员工人脸库"}'
```

### 添加库成员（Base64）

```bash
curl -X POST "http://localhost:8000/api/libraries/1/members/base64" \
  -H "X-API-Key: $API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"name": "张三", "image": "data:image/jpeg;base64,..."}'
```

### 人脸搜索

```bash
# JSON 格式
curl -X POST "http://localhost:8000/api/search/json" \
  -H "X-API-Key: $API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"library_id": 1, "image": "data:image/jpeg;base64,...", "top_k": 10}'

# Form 格式（文件上传）
curl -X POST "http://localhost:8000/api/search?library_id=1" \
  -H "X-API-Key: $API_KEY" \
  -F "file=@face.jpg"
```

## 部署方式

### 方式一：直接部署（生产环境）

```bash
# 安装生产依赖
pip install gunicorn

# 使用 Gunicorn 启动（推荐）
gunicorn main:app -w 4 -b 0.0.0.0:8000 --worker-class uvicorn.workers.UvicornWorker

# 或使用 Uvicorn
uvicorn main:app --host 0.0.0.0 --port 8000 --workers 4
```

### 方式二：Docker 部署

```bash
# 构建镜像
docker build -t arcface-api .

# 运行容器
docker run -d -p 8000:8000 \
  -e API_KEY="your-secret-api-key" \
  -e DATABASE_URL="postgresql://user:pass@host:5432/db" \
  arcface-api
```

### 方式三：Docker Compose 部署（推荐）

```bash
# 启动所有服务
docker compose up -d

# 查看日志
docker compose logs -f

# 停止服务
docker compose down
```

### 方式四：GPU 加速部署

```bash
# 本地安装 CUDA 版本的 onnxruntime
pip install -r requirements-gpu.txt

# 使用 GPU 运行（构建 Dockerfile.gpu：CUDA 12.4 + cuDNN 9 + onnxruntime-gpu）
docker compose -f docker-compose.gpu.yml up -d
```

## GPU 加速配置
`docker-compose.gpu.yml` 构建 `Dockerfile.gpu`（`nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04` +
`onnxruntime-gpu`），默认 `docker-compose.yml` 使用 CPU 版 `onnxruntime`。
宿主机需要 NVIDIA 驱动与 `nvidia-container-toolkit`；该镜像与 GPU provider 尚未在本机实测。
## 环境变量

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `API_KEY` | 无（必填） | `/api/*` 接口的访问密钥，通过 `X-API-Key` 请求头传递 |
| `AUTH_REQUIRED` | `true` | 设为 `false` 可关闭鉴权（仅限本地调试）|
| `CORS_ORIGINS` | `*` | 允许的跨域来源，逗号分隔；生产环境请收敛 |
| `IMPORT_DIRS` | `<项目>/import` | `by-path` 接口允许读取的目录，`:` 分隔 |
| `RATE_LIMIT_PER_MINUTE` | `120` | 每个客户端 IP 每分钟允许的 `/api/*` 请求数（按进程计数），`0` 关闭 |
| `DATABASE_URL` | `sqlite:///./face_recognition.db` | 数据库连接地址，优先于 `config.yaml` |
| `SEARCH_BATCH_SIZE` | `1000` | 1:N 搜索每次读取的成员数，优先于 `search.batch_size` |
| `HOST` | `0.0.0.0` | `startup.py` 监听地址，优先于 `server.host` |
| `PORT` | `8000` | `startup.py` 监听端口，优先于 `server.port` |
| `WORKERS` | SQLite 为 1，其余 4 | `startup.py` 进程数，优先于 `server.workers`；SQLite 与 `RELOAD=true` 强制为 1 |
| `RELOAD` | `false` | `startup.py` 热重载开关，优先于 `server.reload` |

> `HOST` / `PORT` / `WORKERS` / `RELOAD` 只在通过 `python startup.py` 启动时生效；
> 直接用 uvicorn/gunicorn 启动时请用 `--host` / `--port` / `--workers` 参数，
> 并自行执行 `alembic upgrade head`。

## 相似度说明

- **Cosine Similarity**: 余弦相似度，范围 [-1, 1]
- **Similarity Percent**: 转换后的百分比，范围 [0, 100%]
- **判定阈值**: 可在 `config.yaml` 中配置，搜索与比对共用同一阈值（`>=` 判定为同一人）

```yaml
threshold:
  cosine_similarity: 0.5      # 余弦相似度阈值（主阈值）
  similarity_percent: 75      # 仅当 cosine_similarity 缺失时使用
```

搜索接口可用请求参数 `threshold`（余弦，-1~1）或 `threshold_percent`（0~100）覆盖配置，
两者不能同时传入（同时传入返回 `400`）。搜索响应会返回实际使用的阈值：

```json
{
  "threshold": 0.5,
  "threshold_percent": 75.0,
  "skipped_members": 0
}
```

> `skipped_members` 是因特征向量长度异常而被跳过的成员数。

## 常见问题

### 1. 数据库连接失败

确保 PostgreSQL 服务已启动，或切换到 SQLite：

```bash
export DATABASE_URL="sqlite:///./face_recognition.db"
```

### 2. 首次启动慢

首次启动需要下载 ArcFace 模型（约 100MB），请耐心等待。

### 3. 内存占用高

可以减少 `WORKERS` 数量或在 `docker-compose.yml` 中限制内存。

## 测试

测试不需要模型和 GPU（`tests/stubs.py` 会替换 `cv2` / `insightface` / `onnxruntime`）：

```bash
pip install -r requirements-dev.txt
python -m pytest tests -q
```

覆盖范围：

- `tests/test_p0.py`：API Key 鉴权、请求体与单文件大小限制、chunked 中止、Base64 校验、
  导入路径白名单、成员更新顺序、模型懒加载的失败重试与并发初始化、限流。
- `tests/test_p1.py`：模型/阈值/服务配置生效、分批搜索与全量扫描结果一致、损坏特征跳过、
  搜索接口阈值参数、Alembic 升级/降级与 ORM schema 一致、旧库自动 stamp、
  `startup.py` 服务参数解析。

> 迁移测试依赖 `alembic`（已包含在 `requirements-dev.txt`）。

## 已知限制（尚未修复）

- 人脸搜索已按 `SEARCH_BATCH_SIZE` 分批读取与评分，但仍对全库做精确余弦计算，
  没有 pgvector/Faiss 等向量索引；十万级以上库仍需引入 ANN 索引。
- 真实 InsightFace 模型、ONNX Runtime（含 GPU provider）、PostgreSQL 与 Docker 镜像
  均未在本机端到端验证；测试使用 `tests/stubs.py` 替换了 `cv2` / `insightface` / `onnxruntime`。
- 限流是单进程内的固定窗口计数（多 worker 时实际额度按进程数叠加），不是分布式限流。
- 没有审计日志、结构化日志和监控指标（`logs/` 目录会被创建，但没有文件日志）。
- 依赖未锁定版本（仍使用 `>=`），生产部署应生成锁文件。

## 许可证

MIT License

## 数据库迁移

`startup.py` 启动时会自动执行 `alembic upgrade head`；对已由 `create_all()` 创建、
但没有 Alembic 版本的旧库，会自动 `stamp head`（不会重复建表）。手动操作：

```bash
alembic upgrade head     # 升级到最新
alembic downgrade base   # 回滚全部（会删除表）
alembic current          # 查看当前版本
```

## 补充说明

- 向量使用 BLOB 存储；旧库若表结构与当前 ORM 不一致（例如向量存储格式不同），仍需重建库。
- `requirements.txt` / `requirements-gpu.txt` 都包含 `psycopg2-binary`，用于 PostgreSQL。
- 未安装 `alembic` 时，`startup.py` 会回退到 `create_all`（不会迁移已有表结构）。

## 常见问题

### 1. 提示缺少依赖
安装必要依赖：
```bash
pip install -r requirements.txt
```

### 2. CPU 启动较慢
首次启动需下载 ArcFace 模型，之后会缓存。
