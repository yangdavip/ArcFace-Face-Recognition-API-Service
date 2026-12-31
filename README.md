# ArcFace 人脸识别 API 服务

基于 InsightFace (ArcFace `buffalo_l`，512 维特征) 与 FastAPI 的人脸识别服务，提供人脸库管理、成员管理、1:N 检索、1:1 比对和人脸检测能力，支持 CPU / GPU 推理与 SQLite / PostgreSQL 存储。

## 功能特性

- **人脸库管理**：创建、分页查询、详情、更新（名称/描述）、级联删除（删除库会自动清理成员记录与对应磁盘图片文件）。
- **库成员管理**：支持文件上传、服务器本地路径导入（`by-path`）、Base64 三种录入方式；支持更新姓名/图片、按 `member_id` 或业务 `record_id` 查询与删除、分页列表，以及受鉴权保护的成员图片下载（`image_url`）。
- **人脸搜索（1:N）**：支持 `multipart/form-data`、JSON、Base64 三种调用方式；按批次读取库内特征（`search.batch_size` / `SEARCH_BATCH_SIZE`），内存占用不随库大小线性膨胀；损坏或维度不符的成员向量会被跳过并在 `skipped_members` 中计数。
- **人脸比对（1:1）**：上传两张图片计算余弦相似度、相似度百分比、欧氏距离（`[0, 2]`）及是否同一人。
- **人脸检测**：检测图片中的全部人脸（返回 `bbox`、`landmarks`、`score`），无人脸时正常返回 `count: 0`（与录入/搜索/比对不同，后三者要求**恰好一张人脸**）。
- **统一的阈值语义**：搜索和比对默认使用 `config.yaml` 中的 `threshold.cosine_similarity`（默认 `0.5`），请求中可用 `threshold`（`-1` ~ `1`）或 `threshold_percent`（`0` ~ `100`，二者**只能传一个**）覆盖；判定规则统一为余弦相似度 `>= 阈值`。
- **安全与资源保护**：
  - API Key 鉴权（`X-API-Key` 请求头），默认 fail-closed：未设置 `API_KEY` 时应用启动直接失败；`X-Request-ID` 请求追踪（响应头回传，自动过滤危险字符）。
  - 请求体流式限容（`BodySizeLimitMiddleware`，兼容无 `Content-Length` 的分块传输）与单文件大小校验（超限返回 `413`）。
  - 图片真实解码校验（OpenCV/Pillow 解码像素，而非只看文件头或扩展名）、像素上限（`MAX_IMAGE_PIXELS`，默认 5000 万像素，防解压炸弹）、Base64 解码前长度预检与严格字符校验。
  - `by-path` 本地路径白名单（`IMPORT_DIRS`），目录外路径返回 `403`，不存在的白名单内文件返回 `404`/`400`。
  - 进程内 IP 限流（`RATE_LIMIT_PER_MINUTE`，默认 `120` 次/分钟，超限返回 `429` 与 `Retry-After`）。
  - CORS 来源可配置（`CORS_ORIGINS`），交互式文档可通过 `ENABLE_DOCS` / `server.docs` 关闭。
- **可靠性与并发**：
  - 模型惰性加载 + 线程锁（并发首请求只会初始化一次），初始化失败不会被永久缓存，下次请求自动重试；推理并发由 `MODEL_MAX_CONCURRENCY`（默认 `4`）信号量限制。
  - 启动时数据库迁移（Alembic）自动执行；兼容无 `alembic_version` 的历史库（旧表结构先 `stamp 0001_initial` 再升级到 `0002_hardening`，已是当前结构的未标记库直接 `stamp head`）。
  - 成员写入/更新先落盘新文件再提交事务，提交失败自动回滚并清理新文件；删除先提交事务再删磁盘文件，避免半提交导致的数据/文件不一致。
  - 错误码语义统一：参数/图片/人脸数不符 `400`、未认证 `401`、白名单外 `403`、资源不存在 `404`、体积超限 `413`、限流 `429`、模型不可用 `503`、内部异常 `500`（响应不泄露内部异常堆栈）。

## 技术栈

- **后端框架**：FastAPI + Uvicorn
- **人脸识别**：InsightFace (`buffalo_l`) + ONNX Runtime（CPU / CUDA GPU），OpenCV / Pillow 解码
- **数据库**：SQLite（默认）或 PostgreSQL（`psycopg2`），SQLAlchemy 2.x + Alembic 迁移
- **配置**：`config.yaml` + 环境变量（环境变量优先）
- **测试**：pytest + FastAPI TestClient（测试无需安装 InsightFace/GPU，`tests/stubs.py` 仅替换 ML 推理包，图像解码走真实 OpenCV/Pillow 像素解码）

## 项目结构

```text
ArcFaceDome_GPU/
├── main.py                     # FastAPI 应用、路由、鉴权/限流/体积中间件、请求校验
├── database.py                 # SQLAlchemy Engine/Session、ORM 模型与响应 Schema
├── config_loader.py            # config.yaml 读取、数据库 URL 与阈值解析/校验、文档开关
├── face_service.py             # InsightFace 封装（惰性加载、锁、并发信号量、向量归一化与比对）
├── face_recognition.py         # 本地图片识别薄封装（委托 face_service.FaceService，与 Web 服务同一算法实现）
├── startup.py                  # 启动检查、目录/磁盘检查、Alembic 迁移接管与 uvicorn 启动
├── alembic.ini                 # Alembic 配置（script_location 等）
├── migrations/
│   └── versions/
│       ├── 0001_initial.py     # 初始基线（基础表结构）
│       └── 0002_hardening.py   # 外键 CASCADE、旧 JSON 向量转 float32 BLOB、去旧列/冗余索引、约束整理
├── requirements-base.txt       # CPU/GPU 共用基础依赖（不含 onnxruntime 本体）
├── requirements.txt            # CPU 依赖（requirements-base.txt + onnxruntime）
├── requirements-gpu.txt        # GPU 依赖（requirements-base.txt + onnxruntime-gpu）
├── requirements-dev.txt        # 开发与测试依赖（不含模型/推理运行时）
├── Dockerfile                  # CPU 镜像（python:3.11-slim，非 root UID 10001）
├── Dockerfile.gpu              # GPU 镜像（CUDA 12.4.1 + cuDNN 9 + onnxruntime-gpu，非 root UID 10001）
├── docker-compose.yml          # CPU Compose（含可选 profile: postgres）
├── docker-compose.gpu.yml      # GPU Compose（含可选 profile: postgres）
├── .github/workflows/tests.yml # CI：ruff + pytest + docker compose config 校验
├── config.yaml                 # 主配置文件（容器内以只读方式挂载）
├── .env.example                # 环境变量模板（应用本身不自动加载 .env，见下文说明）
├── tests/                      # 无需模型/GPU 的自动化测试套件
├── uploads/                    # 成员图片存储目录（自动创建，可用 UPLOAD_DIR 修改）
├── import/                     # by-path 默认导入白名单目录（自动创建）
└── logs/                       # 日志目录（startup.py 自动创建）
```

## 配置说明

### `config.yaml`

```yaml
database:
  type: sqlite              # 仅支持 sqlite 或 postgresql（不区分大小写）
  url: sqlite:///./face_recognition.db

server:
  host: 0.0.0.0
  port: 8000
  workers: 1                # SQLite 强制为 1；GPU 下多 worker 会成倍占用显存
  reload: false
  docs: true                # 是否暴露 /docs、/redoc、/openapi.json

model:
  name: buffalo_l
  det_size: [640, 640]
  allowed_modules: [detection, recognition]   # 仅加载检测和识别子模型；设为空列表/null 则加载全部

threshold:
  cosine_similarity: 0.5    # 默认余弦阈值 [-1, 1]；缺省时回退到 similarity_percent
  similarity_percent: 75    # 仅当 cosine_similarity 缺失/为 null 时生效

search:
  batch_size: 1000          # 1:N 搜索每批读取的成员数

upload:
  max_file_size: 10485760   # 单个图片最大字节数（10MB）
  allowed_extensions: [jpg, jpeg, png, bmp]
  import_dirs: [import]     # by-path 白名单目录（相对路径基于项目根目录）
```

**关键配置规则**：

1. **数据库 URL 优先级**：环境变量 `DATABASE_URL`（非空） > `config.yaml` 的 `database.url`。
   - 使用 `config.yaml` 时，`database.type` 只能是 `sqlite` 或 `postgresql`，且必须与 `database.url` 前缀匹配（`sqlite...` / `postgresql...`），不匹配或未知 `type` 会直接报错，**不会静默回退 SQLite**。
   - PostgreSQL 推荐 `postgresql+psycopg2://user:pass@host:5432/dbname`（`postgresql://...` 亦可，SQLAlchemy 默认使用 psycopg2 驱动）。
   - SQLite 相对路径（如 `sqlite:///./face_recognition.db`）会相对于**项目根目录**解析并自动创建父目录，不受启动时当前工作目录影响；绝对路径写四个斜杠 `sqlite:////abs/path.db`。
2. **阈值换算关系**：`cos = threshold_percent / 100 * 2 - 1`（即 `threshold_percent = (cos + 1) * 50`）。
   - 例如 `threshold = 0.5` 等价于 `threshold_percent = 75`；`threshold_percent = 50` 对应 `cos = 0.0`。
   - 请求参数中 `threshold` 与 `threshold_percent` **互斥**：同时传入返回 `400`；都不传则使用配置默认值。若配置文件中阈值非法，应用启动即失败（`lifespan` fail-fast）。
3. **模型配置**：
   - 推理 Provider 自动检测：若 `onnxruntime.get_available_providers()` 包含 `CUDAExecutionProvider` 则请求 GPU（`['CUDAExecutionProvider', 'CPUExecutionProvider']`），否则使用 CPU；GPU 设备号为 `0`（CPU 回退时 `ctx_id = -1`）。
   - **GPU 回退检测**：模型加载后服务会检查各模型会话实际生效的 providers（`session.get_providers()`）；若请求了 CUDA 但实际回退到了 CPU 会打印显式警告，设置 `REQUIRE_GPU=true` 时则直接判定模型不可用（返回 503），避免 GPU 镜像静默跑在 CPU 上。
   - `allowed_modules` 默认只加载 `detection` 和 `recognition`，比全量加载 `buffalo_l` 更快、更省显存；注意若手动把 `allowed_modules` 改为不含 `recognition` 的列表，搜索/录入/比对会因缺少识别模型返回 `503`，仅检测接口可用。
4. **`.env` 文件不会被应用自动读取**（项目未依赖 `python-dotenv`）：
   - 本地直接运行：可 `set -a && source .env && set +a` 导出后再启动。
   - `docker compose up`：Compose 会自动读取项目根目录的 `.env` 做 `${VAR}` 变量插值（见 `.env.example`）。

### 环境变量一览

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `API_KEY` | 无（`AUTH_REQUIRED=true` 时必填） | 所有 `/api/*` 接口的访问密钥，客户端通过 `X-API-Key` 传入 |
| `AUTH_REQUIRED` | `true` | 设为 `false`/`0` 可关闭鉴权（仅限本地开发） |
| `DATABASE_URL` | 由 `config.yaml` 决定 | 覆盖数据库连接 URL |
| `HOST` / `PORT` / `WORKERS` / `RELOAD` | `config.yaml` 的 `server.*` | 服务监听地址、端口、worker 数、热重载（仅 `startup.py` 读取；`RELOAD=true` 强制单 worker） |
| `ENABLE_DOCS` | `true`（或 `server.docs`） | 是否开放 `/docs`、`/redoc`、`/openapi.json`；空字符串视为未设置 |
| `CORS_ORIGINS` | `*` | 允许的跨域来源，逗号分隔 |
| `RATE_LIMIT_PER_MINUTE` | `120` | 每客户端 IP 每分钟允许的 `/api/*` 请求数（按进程计数）；`0` 表示关闭限流 |
| `IMPORT_DIRS` | `config.yaml` 的 `upload.import_dirs`（默认 `import`） | `by-path` 允许读取的目录列表（macOS/Linux `:` 分隔，Windows `;` 分隔） |
| `UPLOAD_DIR` | `<项目根>/uploads` | 成员原图存储目录 |
| `SEARCH_BATCH_SIZE` | `config.yaml` 的 `search.batch_size`（默认 `1000`） | 1:N 搜索每批读取的成员数 |
| `MAX_REQUEST_SIZE` | `max_file_size * 2 + 1MB`（默认 21MB） | 单请求体最大字节数，超限返回 `413` |
| `MAX_IMAGE_PIXELS` | `50000000` | 解码后图片最大像素数（宽×高），超限返回 `400` |
| `MODEL_WARMUP` | `true` | 启动时是否预热模型（失败仅告警不阻断启动，后续请求会重试） |
| `MODEL_MAX_CONCURRENCY` | `4` | 单进程内模型推理最大并发数（信号量上限，最小为 1） |
| `REQUIRE_GPU` | `false` | 为 `true` 时，若请求了 CUDA 但模型会话实际回退到 CPU，模型判定不可用（503）而不是静默用 CPU |
| `INSIGHTFACE_HOME` | `~/.insightface`（容器中 `HOME=/app`，即 `/app/.insightface`） | InsightFace 模型缓存根目录，模型位于 `$INSIGHTFACE_HOME/models/<model.name>/` |
| `STRICT_MODEL_CHECK` | `false` | 为 `true` 时，`startup.py` 在本地找不到模型 `.onnx` 文件会直接启动失败 |

> **多 worker 注意事项**：限流计数与模型实例都是**进程内**的。N 个 worker 意味着实际限流额度约为 `N × RATE_LIMIT_PER_MINUTE`，且每个 worker 会各自加载一份完整模型（GPU 下显存占用也近似乘以 N）。SQLite 会被强制限制为 `workers=1`；如需在 PostgreSQL + GPU 下扩容并发，建议优先调大单进程内的 `MODEL_MAX_CONCURRENCY` 并配合外部网关限流。

## 快速开始

### 方式一：Docker Compose（推荐）

前置条件：Docker Engine / Docker Desktop（GPU 部署还需 NVIDIA 驱动、`nvidia-container-toolkit` 以及 CUDA 12.x / cuDNN 9 兼容环境）。

```bash
cd ArcFaceDome_GPU

# 1. 准备环境变量与导入目录
cp .env.example .env
# 生成随机 API_KEY 并写入 .env（会覆盖 .env 中已有的 API_KEY 行，保留其他配置）
python3 -c 'import secrets, pathlib; p = pathlib.Path(".env"); lines = [l for l in p.read_text().splitlines() if not l.startswith("API_KEY=")]; p.write_text("\n".join(lines + ["API_KEY=" + secrets.token_hex(32)]) + "\n")'
mkdir -p import

# 2. 启动 CPU 版本
docker compose up -d --build

# 或启动 GPU 版本（显式指定 GPU Compose 文件）
docker compose -f docker-compose.gpu.yml up -d --build

# 3. 查看日志与健康状态
docker compose logs -f api
curl http://localhost:8000/health
```

**使用 Compose 内置 PostgreSQL**：

在 `.env` 中配置：

```dotenv
API_KEY=你的随机密钥
DATABASE_URL=postgresql+psycopg2://postgres:你的密码@db:5432/face_recognition
POSTGRES_PASSWORD=你的密码
```

然后启动（`db` 服务位于 `postgres` profile 下）：

```bash
docker compose --profile postgres up -d --build
```

> **注意**：
> - 数据库数据、上传图片、日志、模型缓存分别存放在命名卷 `appdata`、`uploads`、`logs`、`models` 中，容器重建后保留。
> - Compose 把宿主机的 `./import` 以**只读**方式挂载到容器的 `/app/import`，并把容器内 `IMPORT_DIRS` 默认设为 `/app/import`。因此调用 `by-path` 时传的是**容器内路径**（例如 `/app/import/face.jpg`），或者传相对于容器工作目录 `/app` 且在白名单内的路径。
> - 模型文件**没有预打包进镜像**。首次启动时若命名卷中没有模型且 `MODEL_WARMUP=true`（默认），服务会在启动预热阶段从 InsightFace 官方源自动下载 `buffalo_l` 到 `models` 卷（首次需外网，预热失败不会中断启动，后续请求会继续重试下载）。**离线/内网部署**请提前将解压后的模型文件（`buffalo_l` 下的 `w600k_r50.onnx`、`det_10g.onnx` 等 `.onnx` 文件）放入宿主目录并通过卷挂载或拷入 `models` 卷对应目录 `/app/.insightface/models/buffalo_l/`，可配合 `STRICT_MODEL_CHECK=true` 做启动强校验。

### 方式二：本地运行

要求：Python 3.10+（CPU 镜像与 CI 使用 Python 3.11；GPU 镜像基于 Ubuntu 22.04 使用 Python 3.10，代码兼容 3.10+）。
依赖已在 `requirements*.txt` 中限定主版本上下限（`insightface==0.7.3`、`numpy<2`、`opencv-python<5`、`onnxruntime-gpu` 对齐 CUDA 12.4/cuDNN 9）。因 `insightface==0.7.3` 仅提供源码包，本地安装前请先执行 `pip install "numpy>=1.24,<2" "Cython<3" "setuptools>=65,<76" wheel`，再执行 `pip install --no-build-isolation insightface==0.7.3`，最后 `pip install -r requirements.txt`（Docker 镜像构建已自动按此顺序处理）。

```bash
cd ArcFaceDome_GPU
python3.11 -m venv venv
source venv/bin/activate

# CPU 推理环境
pip install -r requirements.txt

# （可选）GPU 推理环境：请改用 requirements-gpu.txt，并确保本机 CUDA/cuDNN 与 onnxruntime-gpu 版本匹配
# pip install -r requirements-gpu.txt

# 设置 API_KEY 并启动（startup.py 会依次执行目录/磁盘检查、数据库迁移、模型检查并拉起 uvicorn）
export API_KEY="$(openssl rand -hex 32)"
python startup.py
```

`startup.py` 启动流程：

1. 检查运行依赖、目录结构（自动创建 `uploads`、`import`、`logs`）与磁盘剩余空间（低于 1GB 阻断，低于 5GB 告警）。
2. 等待数据库就绪并执行 `alembic upgrade head`（自动处理未标记的历史库，见下文「数据库迁移与历史数据」）。
3. 检查本地模型文件是否存在（默认仅告警，首用时自动下载）。
4. 按 `HOST` / `PORT` / `WORKERS` / `RELOAD`（或 `config.yaml` 的 `server.*`）启动 Uvicorn。

> **直接用 `uvicorn main:app` / Gunicorn 启动**：应用 `lifespan` 同样会自动执行 `ensure_database_schema()` 迁移和模型预热，但**不会**执行 `startup.py` 的磁盘空间、端口、目录预检和 `WORKERS` 强制规则；多 worker 参数需通过 uvicorn/gunicorn 自身参数传入（SQLite 下请务必保持 1 个 worker）。

### 验证与文档

- 存活/数据库健康检查：`GET /health`（无需鉴权；数据库正常返回 `200 {"status":"ok","database":"connected"}`，数据库异常返回 `503`）。注意 **`/health` 只检查数据库，不检查模型是否已加载就绪**；模型未就绪时推理接口会返回 `503`。
- 根路径信息：`GET /`（无需鉴权，返回服务名和版本）。
- 交互式文档：默认 `http://localhost:8000/docs`（Swagger UI）与 `/redoc`（生产环境可通过 `ENABLE_DOCS=false` 或 `server.docs: false` 关闭）。

## 数据库迁移与历史数据

- 迁移版本链：`0001_initial` → `0002_hardening`。
  - `0001_initial`：创建 `face_libraries` 和 `face_members` 基础表及初始索引（如 `ix_face_members_library_id(library_id)`）。
  - `0002_hardening`（幂等）：删除历史遗留的冗余 `embedding` 列、将旧版 JSON 文本向量解析为 `float32` 二进制并将 `embedding_vector` 规范为 `BLOB`（PostgreSQL 为 `BYTEA`）、清理冗余索引（`ix_face_libraries_id`、`ix_face_members_id`、`ix_face_members_record_id`、`ix_member_library_created` 等）、补齐 `record_id` 命名唯一约束 `uq_face_members_record_id`、补齐外键 `ON DELETE CASCADE`（`fk_face_members_library_id_face_libraries`），并建立复合索引 `ix_face_members_library_id(library_id, id)` 以加速分页和搜索。
- **迁移并发安全与接管规则**（`startup.py` 与 `lifespan` 自动执行）：
  - 进程内线程锁 + 跨进程锁（SQLite 在数据库旁使用 `fcntl` 文件锁 `.migrate.lock`，PostgreSQL 使用 `pg_advisory_lock(947215)`），并在锁内二次检查版本，避免多实例同时启动重复迁移。
  - 若数据库已有业务表但没有 `alembic_version` 记录：先进行结构兼容性检查（`_schema_can_be_adopted`）；兼容（包含旧版含 `embedding` 列的表结构以及 `create_all` 建出的当前结构）则 `stamp 0001_initial` 后执行 `upgrade head`；**不兼容则直接报错退出，拒绝盲目 stamp**。
  - 曾被旧版本盲目 `stamp 0001_initial` 但未真正升级的数据库，也会通过幂等的 `0002_hardening` 自动补齐结构修复。
  - 迁移完成后自动校验：业务表存在、`version_num` 等于 head、冗余 `embedding` 列已清除且 `embedding_vector` 存在、SQLite `PRAGMA foreign_key_check` 无外键违规。
- 手动执行迁移：

  ```bash
  alembic upgrade head
  alembic current
  alembic history
  ```

  > 注意：直接执行 `alembic upgrade head` 仅适用于已有 `alembic_version` 表的库；**未标记版本的历史旧库**请直接运行 `python startup.py`（或启动应用一次），由 `ensure_database_schema()` 在跨进程锁保护下自动检查结构、转换旧向量并标记基线，否则 `0001_initial` 会因表已存在而报错。

- 如果 `config.yaml` 的数据库配置不合法，`startup.py` 会打印明确错误并以非零状态退出，不会绕过配置使用默认 SQLite。


> **旧版向量格式自动转换**：`54b0a18` 等早期版本以 JSON 文本（`json.dumps`）存于 `embedding_vector TEXT` 并保留 `embedding FLOAT` 冗余列。`0002_hardening` 会将 JSON 文本逐行解析为 `float32` 二进制（BLOB/`BYTEA`）并删除 `embedding` 列；迁移前会做只读预检，遇到无法解析的损坏向量会中止迁移且不修改原表。若存在服务器时区偏差，应用统一按 UTC 写入时间戳并以 ISO-8601 带时区偏移返回。

## 运行测试

测试套件不依赖 InsightFace / ONNX Runtime / GPU（在未安装 OpenCV 的精简环境会自动注入基于 Pillow 真实像素解码的 `cv2` 替代实现），测试覆盖鉴权、限流、体积/像素边界、Base64 解析、人脸数与模型错误语义、CRUD 与级联删除、路径白名单、事务与磁盘一致性、迁移接管、并发与配置校验等。

```bash
# 使用精简测试环境（无 cv2 / insightface / onnxruntime）
pip install -r requirements-dev.txt
ruff check .
pytest tests/ -q

# 若使用项目自带 venv（装有 cv2），同样可以直接运行
./venv/bin/python -m pytest tests/ -q
```

CI 定义见 `.github/workflows/tests.yml`，会自动执行 `ruff check .`、`pytest tests -q` 以及三套 `docker compose config -q` 配置静态校验。

## 接口文档与本地脚本

- 详细接口字段、请求/响应示例与错误码说明请见 [API.md](API.md)。
- `face_recognition.py` 是本地命令行人脸识别示例脚本，内部复用 `face_service.FaceService`（与 Web 服务同一实现），单独运行时不会启动 FastAPI 服务。
