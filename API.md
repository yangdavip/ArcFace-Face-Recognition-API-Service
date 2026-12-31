# ArcFace 人脸识别 API 接口文档

本文档基于当前代码实现整理，与 `main.py` 中的路由、参数校验和响应结构一一对应。

- **Base URL**：`http://localhost:8000`
- **交互式文档**：`http://localhost:8000/docs`（Swagger UI）、`http://localhost:8000/redoc`（可通过 `ENABLE_DOCS=false` 或 `server.docs: false` 关闭）

## 通用约定

### 1. 认证与请求追踪

- 所有 `/api/*` 接口默认必须携带请求头 `X-API-Key: <API_KEY>`。密钥由部署方自行生成（如 `openssl rand -hex 32`）并通过环境变量 `API_KEY` 注入服务。
- `/`、`/health`、`/docs`、`/redoc`、`/openapi.json` 不要求 API Key。设置 `AUTH_REQUIRED=false` 可关闭鉴权（仅建议本地开发使用）。
- 客户端可选传入 `X-Request-ID` 请求头（仅接受 1–64 个 ASCII 字母数字、`-`、`_` 字符），合法时原样在响应头 `X-Request-ID` 返回；为空、超长或含非 ASCII/特殊字符时由服务端生成新的 UUID。所有响应（包括 `413`、`429`、`500`）均携带 `X-Request-ID`。
- 中间件外层到内层顺序为 `CORS → 请求日志/Request-ID → 限流 → 请求体大小限制 → 鉴权`：预检 `OPTIONS` 不消耗限流配额也不鉴权，`429`/`413`/`500` 响应同样带有 CORS 响应头。

下文示例假设已在 shell 中导出密钥：

```bash
export API_KEY="你的随机密钥"
```

### 2. 请求体与图片限制

| 项目 | 规则 | 超限状态码 |
| --- | --- | --- |
| 请求体总字节数 | 默认 `21MB`（`max_file_size * 2 + 1MB`，可用 `MAX_REQUEST_SIZE` 覆盖）；包含无 `Content-Length` 的 chunked 流式请求，边接收边计数，超限立即中断 | `413` |
| 单个图片字节数 | 默认 `10MB`（10,485,760 字节，`config.yaml` 的 `upload.max_file_size`） | `413` |
| Base64 长度 | 去除空白后的 Base64 字符串长度不得超过 `ceil(max_file_size * 4 / 3) + 4`（解码前预检） | `413` |
| 格式 | `jpg` / `jpeg` / `png` / `bmp`（multipart 文件检查文件名扩展名 + 文件魔数；Base64 检查魔数与像素解码；扩展名与内容不符返回 `400`） | `400` |
| 图片可解码性 | 必须通过 OpenCV 真实解码为像素（仅伪造文件头、截断或损坏的图片会被拒绝） | `400` |
| 图片像素数 | 宽 × 高 ≤ `MAX_IMAGE_PIXELS`（默认 50,000,000 像素，防解压炸弹） | `400` |
| 宽高尺寸 | 宽和高均须为正整数像素 | `400` |

**Base64 兼容说明**：
- 支持纯 Base64 字符串，也支持 `data:image/jpeg;base64,...` 形式的 Data URI（非 `;base64` 的 Data URI 会返回 `400`）。
- 容忍换行、空格、制表符等空白字符，也容忍缺少末尾 `=` 填充（长度模 4 余 2 或余 3 时自动补齐；模 4 余 1 属非法编码，直接返回 `400`）。
- 非 Base64 字符集（`validate=True` 严格模式）、逗号格式错误的字符串返回 `400`。

### 3. 人脸数量语义

- **要求恰好 1 张人脸的接口**：成员录入（multipart / by-path / base64）、成员更新（当携带新图片时）、所有搜索接口（`/api/search`、`/api/search/json`、`/api/search/base64`）、人脸比对（`/api/compare`）。
  - 未检测到人脸 → `400`（`detail` 含 `"No face detected in image"`）
  - 检测到多张人脸 → `400`（`detail` 含 `"Multiple faces detected in image"`）
- **检测接口**（`/api/detect`、`/api/detect/base64`、`/api/detect/confidence`、`/api/detect/confidence/base64`）：允许多张或零张人脸，始终返回 `200` 与 `{"faces": [...], "count": N}`。

### 4. 阈值与 top_k 规则

- `threshold`：余弦相似度阈值，范围 `[-1.0, 1.0]`（有限浮点数）。
- `threshold_percent`：百分比阈值，范围 `[0.0, 100.0]`，换算公式为 `cos = threshold_percent / 100 * 2 - 1`（例：`75` 等价于 `0.5`，`50` 等价于 `0.0`）。
- **二者互斥**：同时传入 `threshold` 和 `threshold_percent` 返回 `400`。
- **缺省值**：两者都不传时使用 `config.yaml` 的 `threshold.cosine_similarity`（默认 `0.5`；若其为空则使用 `similarity_percent`）。
- **判定边界**：搜索结果仅包含 `cosine_similarity >= threshold` 的成员；比对接口的 `is_same` 判定同样为 `cosine_similarity >= threshold`。
- **`top_k`**：整数，`1` ~ `1000`。非整数类型触发参数解析错误 `422`；超出 `[1, 1000]` 整数范围返回 `400`。搜索结果是按 `similarity` 降序排列的前 `top_k` 条，分数相同时按 `member_id` 升序排列，保证跨批次扫描结果稳定一致。

### 5. 本地路径导入（`by-path`）白名单

- `/api/libraries/{library_id}/members/by-path` 只能读取 `IMPORT_DIRS` 环境变量（或 `config.yaml` 的 `upload.import_dirs`）列出的目录内的文件。
- 相对目录基于项目根目录解析；请求传入绝对路径或相对路径均可，服务端会解析符号链接（`resolve()`）后检查是否位于白名单目录内，目录外一律返回 `403`。
- Docker Compose 默认把宿主机 `./import` 只读挂载到容器 `/app/import`，并把 `IMPORT_DIRS` 设为 `/app/import`，因此传容器内路径 `/app/import/xxx.jpg` 即可。

### 6. 通用响应结构说明

- **成员响应 `MemberResponse`**（成员创建/详情/更新接口）：
  ```json
  {
    "id": 1,
    "record_id": "9a1f...-uuid",
    "library_id": 1,
    "name": "张三",
    "image_path": "/app/uploads/a1b2c3....jpg",
    "image_url": "/api/libraries/1/members/1/image",
    "face_info": {
      "bbox": [120.5, 100.2, 260.4, 275.8],
      "landmarks": [[180.1, 150.2], [220.3, 151.0], [200.2, 175.5], [175.0, 210.1], [225.0, 209.8]],
      "det_score": 0.998
    },
    "created_at": "2026-12-31T04:00:00+00:00",
    "updated_at": "2026-12-31T04:00:00+00:00"
  }
  ```
  > - `image_path` 是**服务器文件系统路径**（仅为兼容保留，请勿在外部网络中直接拼接访问）；客户端获取图片请使用 `image_url`（见 3.10，走 `/api/*` 鉴权保护）。
  > - 时间戳为 ISO-8601 UTC 时间并带明确时区标识（如 `+00:00` 或 `Z`）。详情查询接口（3.5、3.7）返回的 `face_info` 为 `null`（历史记录不重复跑模型推理）；创建成员与携带图片更新成员时返回本次推理的 `face_info`。
  > - `face_info.landmarks` 为 5 个关键点的 `(x, y)` 坐标列表（左眼、右眼、鼻尖、左嘴角、右嘴角）。

- **人脸库响应 `FaceLibrarySchema`**（`id`、`name`、`description`）：
  ```json
  {
    "id": 1,
    "name": "员工库",
    "description": "内部员工人脸库"
  }
  ```
  > 人脸库接口不返回 `created_at` / `updated_at`（字段存在于数据库表中，但未包含在响应 Schema 中）。

- **错误响应格式**：统一为 JSON `{"detail": "错误说明"}`，但请求参数类型校验失败（FastAPI/Pydantic `422`）返回 `{"detail": [{"type": ..., "loc": [...], "msg": ...}]}` 数组结构。

### 7. 错误码速查

| 状态码 | 典型场景 |
| --- | --- |
| `400` | 库名/成员名为纯空白、库重名、图片损坏/格式不支持/魔数与扩展名不符/像素超限、非法 Base64、`threshold`/`threshold_percent` 越界或同时传入、`top_k` 不在 1–1000、搜索缺少 `library_id` 或 `file`/`image` 缺失或同时提供、图片未检出人脸或检出多张人脸 |
| `401` | 缺少 `X-API-Key` 或密钥错误（`{"detail": "Missing or invalid API key. Provide via X-API-Key header."}`） |
| `403` | `by-path` 的 `image_path` 不在 `IMPORT_DIRS` 白名单目录内 |
| `404` | 人脸库、成员 `id` 或 `record_id` 不存在，或成员图片文件不可用 |
| `413` | 请求体总大小超限（含 chunked）、单文件超限、Base64 预检长度超限 |
| `422` | FastAPI/Pydantic 请求模型校验失败（如 `name` 为空字符串 `""` 或长度 >100、`page < 1`、`page_size > 100`、`library_id` 非整数、`top_k` 为非整数文本、`name`/`file` 必填字段缺失） |
| `429` | 超出 `RATE_LIMIT_PER_MINUTE`（默认 120 次/分钟/进程），响应带 `Retry-After` 秒数 |
| `500` | 服务端内部异常（响应固定为通用 `detail`，不会把数据库密码或堆栈暴露给客户端） |
| `503` | 人脸识别模型未加载成功、初始化失败（如显存不足、CUDA 驱动异常、离线且本地无模型）或识别子模型未启用（`Face recognition model is unavailable`）；`/health` 数据库连接异常时也返回 `503` |

> 注意：参数校验**先于**模型推理执行。非法阈值、`top_k`、成员姓名或图片格式会在进入 GPU 推理前直接拒绝。

---

## 目录

1. [基础与健康检查](#1-基础与健康检查)
2. [人脸库管理](#2-人脸库管理)
3. [库成员管理](#3-库成员管理)
4. [人脸搜索（1:N）](#4-人脸搜索1n)
5. [人脸检测](#5-人脸检测)
6. [人脸比对（1:1）](#6-人脸比对11)
7. [客户端调用示例](#7-客户端调用示例)

---

## 1. 基础与健康检查

### 1.1 根路径信息

- `GET /`（无需认证）

**响应 `200`**：
```json
{"message": "ArcFace Face Recognition API", "version": "1.0.0"}
```

### 1.2 健康检查

- `GET /health`（无需认证）

**说明**：实际执行 `SELECT 1` 检查数据库连通性（供 Docker HEALTHCHECK 使用）。**不检查模型是否就绪**。

**响应 `200`（正常）**：
```json
{"status": "ok", "database": "connected"}
```

**响应 `503`（数据库不可用）**：
```json
{"status": "error", "database": "disconnected"}
```

---

## 2. 人脸库管理

### 2.1 创建人脸库

- `POST /api/libraries`
- **Content-Type**：`application/json`

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `name` | string | 是 | 长度 1–100（空字符串触发 422；纯空格触发 400）。首尾空白会被去除，重名返回 `400` |
| `description` | string \| null | 否 | 描述信息，默认 `null` |

**cURL**：
```bash
curl -X POST "http://localhost:8000/api/libraries" \
  -H "X-API-Key: $API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"name": "员工库", "description": "内部员工人脸库"}'
```

**响应 `200`**：
```json
{"id": 1, "name": "员工库", "description": "内部员工人脸库"}
```

**常见错误**：`400`（重名 `"Library name already exists"` 或纯空白 `"Library name cannot be blank"`）、`422`（字段缺失/超长）。

### 2.2 获取人脸库列表（分页）

- `GET /api/libraries`

| 查询参数 | 类型 | 默认 | 约束 | 说明 |
| --- | --- | --- | --- | --- |
| `page` | int | 1 | ≥ 1 | 页码，从 1 开始 |
| `page_size` | int | 20 | 1–100 | 每页数量（最大 100） |

> 返回值是数组（非包裹分页对象）。库数量超过 `page_size` 时必须翻页获取后续页，否则只会拿到第一页。

**cURL**：
```bash
curl -X GET "http://localhost:8000/api/libraries?page=1&page_size=20" \
  -H "X-API-Key: $API_KEY"
```

**响应 `200`**：
```json
[
  {"id": 1, "name": "员工库", "description": "内部员工人脸库"}
]
```

### 2.3 获取人脸库详情

- `GET /api/libraries/{library_id}`

**cURL**：
```bash
curl -X GET "http://localhost:8000/api/libraries/1" \
  -H "X-API-Key: $API_KEY"
```

**响应 `200`**：
```json
{"id": 1, "name": "员工库", "description": "内部员工人脸库"}
```

**错误**：`404`（库不存在）。

### 2.4 修改人脸库

- `PUT /api/libraries/{library_id}`
- **Content-Type**：`application/json`

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `name` | string \| null | 否 | 新名称（长度 1–100，不能为纯空白或与其他库重名）；传 `null` 或不传表示不修改 |
| `description` | string \| null | 否 | 新描述。不传该键时保持原描述不变；显式传 `"description": null` 会将描述清空为 `null`（也可传空字符串 `""`） |

> 若 `name` 和 `description` 都不传，接口仍会正常返回当前库信息（不做修改）。

**cURL**：
```bash
curl -X PUT "http://localhost:8000/api/libraries/1" \
  -H "X-API-Key: $API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"name": "新员工库", "description": "更新后的描述"}'
```

**响应 `200`**：
```json
{"id": 1, "name": "新员工库", "description": "更新后的描述"}
```

**错误**：`400`（纯空白名称、与其他库重名）、`404`（库不存在）、`422`（长度超界或字段类型错误）。

### 2.5 删除人脸库

- `DELETE /api/libraries/{library_id}`

删除库本身及其名下**全部成员记录**（数据库外键 `ON DELETE CASCADE` + ORM `delete-orphan`），并在事务提交成功后清理成员对应的磁盘图片文件。

**cURL**：
```bash
curl -X DELETE "http://localhost:8000/api/libraries/1" \
  -H "X-API-Key: $API_KEY"
```

**响应 `200`**：
```json
{"message": "Library deleted successfully"}
```

**错误**：`404`（库不存在）。

---

## 3. 库成员管理

> 成员模型字段：`id`（库内自增主键）、`record_id`（全局 UUID 字符串，可用于外部业务关联）、`library_id`、`name`（1–100 字符，首尾去空白，不能为纯空格）、`image_path`、`embedding_vector`（L2 归一化 512 维 float32，接口不返回原始向量）。

### 3.1 添加库成员（文件上传）

- `POST /api/libraries/{library_id}/members`
- **Content-Type**：`multipart/form-data`

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `name` | string (form) | 是 | 成员姓名，长度 1–100，不能为纯空白（首尾空白自动去除） |
| `file` | file | 是 | 图片文件（jpg/jpeg/png/bmp，≤10MB，须恰好包含 1 张人脸） |

**cURL**：
```bash
curl -X POST "http://localhost:8000/api/libraries/1/members" \
  -H "X-API-Key: $API_KEY" \
  -F "name=张三" \
  -F "file=@/path/to/face.jpg"
```

**响应 `200`**：返回 `MemberResponse`（含本次推理的 `face_info`）。

**错误**：`400`（无脸/多脸/图片非法/姓名纯空白）、`404`（人脸库不存在）、`413`（文件过大）、`422`（缺少 name 或 file）。

### 3.2 添加库成员（本地文件路径）

- `POST /api/libraries/{library_id}/members/by-path`
- **Content-Type**：`application/json`

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `name` | string | 是 | 成员姓名（规则同 3.1） |
| `image_path` | string | 是 | 服务器（或容器）内图片路径，必须在 `IMPORT_DIRS` 白名单目录下 |

> 导入时会把图片字节复制到服务自己的 `uploads` 目录中保存（后续删除成员删除的是副本，不会删除你白名单目录中的原始文件）。非扩展名白名单后缀（如 `.txt`）即使内容是 JPEG 也会被扩展名校验拒绝。

**cURL**：
```bash
curl -X POST "http://localhost:8000/api/libraries/1/members/by-path" \
  -H "X-API-Key: $API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"name": "李四", "image_path": "/app/import/lisi.jpg"}'
```

**响应 `200`**：返回 `MemberResponse`。

**错误**：`400`（白名单内文件不存在 `"Image file not found"`、文件不可读、图片格式/大小/人脸数不符、姓名非法）、`403`（路径不在白名单目录下）、`404`（人脸库不存在）。

### 3.3 添加库成员（Base64）

- `POST /api/libraries/{library_id}/members/base64`
- **Content-Type**：`application/json`

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `name` | string | 是 | 成员姓名（规则同 3.1） |
| `image` | string | 是 | Base64 字符串（或 `data:image/...;base64,...`） |

**cURL**：
```bash
curl -X POST "http://localhost:8000/api/libraries/1/members/base64" \
  -H "X-API-Key: $API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"name": "王五", "image": "/9j/4AAQSkZJRg..."}'
```

**响应 `200`**：返回 `MemberResponse`。

### 3.4 分页查询库成员

- `GET /api/libraries/{library_id}/members`

| 查询参数 | 类型 | 默认 | 约束 |
| --- | --- | --- | --- |
| `page` | int | 1 | ≥ 1 |
| `page_size` | int | 10 | 1–100 |

**cURL**：
```bash
curl -X GET "http://localhost:8000/api/libraries/1/members?page=1&page_size=10" \
  -H "X-API-Key: $API_KEY"
```

**响应 `200`**（`PaginatedResponse`）：
```json
{
  "total": 25,
  "page": 1,
  "page_size": 10,
  "items": [
    {
      "id": 1,
      "record_id": "9a1f...",
      "library_id": 1,
      "name": "张三",
      "image_path": "/app/uploads/a1b2....jpg",
      "image_url": "/api/libraries/1/members/1/image",
      "created_at": "2026-12-31T04:00:00Z",
      "updated_at": "2026-12-31T04:00:00Z"
    }
  ]
}
```

> 列表项字段为 `FaceMemberSchema`（`id`、`record_id`、`library_id`、`name`、`image_path`、`image_url`、`created_at`、`updated_at`），按 `id` 升序排列；不返回 `embedding_vector` 特征二进制和 `face_info`。按 ID 查详情（3.5）或按 `record_id` 查详情（3.7）才会返回 `MemberResponse`（含 `face_info: null`）。

**错误**：`404`（人脸库不存在）、`422`（分页参数越界）。

### 3.5 根据 member_id 查询成员

- `GET /api/libraries/{library_id}/members/{member_id}`

**cURL**：
```bash
curl -X GET "http://localhost:8000/api/libraries/1/members/1" \
  -H "X-API-Key: $API_KEY"
```

**响应 `200`**：`MemberResponse`（`face_info` 为 `null`）。

**错误**：`404`（成员不存在或不属于该库）。

### 3.6 更新库成员

- `PUT /api/libraries/{library_id}/members/{member_id}`
- **Content-Type**：`application/json`

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `name` | string \| null | 否 | 新姓名（1–100 字符，非纯空白） |
| `image` | string \| null | 否 | 新图片的 Base64（若传入，会重新做人脸检测与特征提取，并替换磁盘上的旧图片） |

**行为说明**：
- 仅传 `name`：只改名，不跑模型推理，返回的 `face_info` 为 `null`。
- 传了有效 `image`：提取新特征写入库中并保存新图片，**数据库提交成功后再删除旧图片文件**；若数据库提交失败，自动回滚并清理新写入的文件。
- 两者都为空（如 `{}`）：不修改任何字段，返回原记录（`face_info` 为 `null`）。

**cURL**：
```bash
# 只更新姓名
curl -X PUT "http://localhost:8000/api/libraries/1/members/1" \
  -H "X-API-Key: $API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"name": "张三（新）"}'

# 更新姓名和图片
curl -X PUT "http://localhost:8000/api/libraries/1/members/1" \
  -H "X-API-Key: $API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"name": "张三", "image": "/9j/4AAQSkZJRg..."}'
```

**响应 `200`**：返回 `MemberResponse`。

**错误**：`400`（姓名空白、图片非法、多脸/无脸）、`404`（库或成员不存在，成员必须属于 `{library_id}`）。

### 3.10 下载成员图片

- `GET /api/libraries/{library_id}/members/{member_id}/image`
- **鉴权**：与其他 `/api/*` 接口相同，需携带 `X-API-Key`（`AUTH_REQUIRED=true` 时）。

**cURL**：
```bash
curl -X GET "http://localhost:8000/api/libraries/1/members/1/image" \
  -H "X-API-Key: $API_KEY" -o member.jpg
```

**响应 `200`**：二进制图片流，`Content-Type` 与图片格式对应（`image/jpeg`、`image/png` 或 `image/bmp`）。

**安全与错误说明**：
- 服务端仅返回位于 `UPLOAD_DIR` 目录内且真实存在的图片文件；若数据库 `image_path` 被篡改到目录外或文件已丢失，一律返回 `404`，不会读取任意服务器文件。
- 错误：`401`（未认证）、`404`（成员不属于该库、无图片记录或图片文件不可用）。

---

### 3.7 根据 record_id 查询成员

- `GET /api/libraries/{library_id}/members/by-record/{record_id}`

**cURL**：
```bash
curl -X GET "http://localhost:8000/api/libraries/1/members/by-record/9a1f-uuid" \
  -H "X-API-Key: $API_KEY"
```

**响应 `200`**：`MemberResponse`（`face_info` 为 `null`）。

**错误**：`404`（成员不存在或不属于该库）。

### 3.8 根据 record_id 删除成员

- `DELETE /api/libraries/{library_id}/members/by-record/{record_id}`

先提交数据库删除事务，成功后删除对应磁盘图片。

**cURL**：
```bash
curl -X DELETE "http://localhost:8000/api/libraries/1/members/by-record/9a1f-uuid" \
  -H "X-API-Key: $API_KEY"
```

**响应 `200`**：
```json
{"message": "Member deleted successfully"}
```

### 3.9 根据 member_id 删除成员

- `DELETE /api/libraries/{library_id}/members/{member_id}`

语义与 3.8 相同，使用库内整数主键定位成员。

**cURL**：
```bash
curl -X DELETE "http://localhost:8000/api/libraries/1/members/1" \
  -H "X-API-Key: $API_KEY"
```

**响应 `200`**：
```json
{"message": "Member deleted successfully"}
```

---

## 4. 人脸搜索（1:N）

在指定人脸库中查找与查询图片最相似的前 `top_k` 个成员。图片必须恰好包含 1 张人脸。

### 4.1 人脸搜索（multipart/form-data）

- `POST /api/search`
- **Content-Type**：`multipart/form-data`

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `library_id` | int (form) | 是 | 目标人脸库 ID（缺失返回 `400`，非整数返回 `422`） |
| `file` | file | 二选一 | 上传的图片文件 |
| `image` | string (form) | 二选一 | Base64 图片字符串（可与文件二选一；与 `file` 同时提供返回 `400`） |
| `top_k` | int (form) | 否 | 返回条数上限，默认 `10`，范围 `1–1000` |
| `threshold` | float (form) | 否 | 余弦阈值 `[-1, 1]` |
| `threshold_percent` | float (form) | 否 | 百分比阈值 `[0, 100]`（与 `threshold` 互斥） |

**cURL（上传文件）**：
```bash
curl -X POST "http://localhost:8000/api/search" \
  -H "X-API-Key: $API_KEY" \
  -F "library_id=1" \
  -F "top_k=5" \
  -F "threshold=0.5" \
  -F "file=@/path/to/query.jpg"
```

**cURL（表单携带 Base64）**：
```bash
curl -X POST "http://localhost:8000/api/search" \
  -H "X-API-Key: $API_KEY" \
  -F "library_id=1" \
  -F "top_k=5" \
  -F "image=/9j/4AAQSkZJRg..."
```

**响应 `200`**：
```json
{
  "query_face": {
    "bbox": [120.5, 100.2, 260.4, 275.8],
    "landmarks": [[180.1, 150.2], [220.3, 151.0], [200.2, 175.5], [175.0, 210.1], [225.0, 209.8]],
    "det_score": 0.998
  },
  "results": [
    {
      "member_id": 1,
      "name": "张三",
      "similarity": 0.642,
      "similarity_percent": 82.1
    }
  ],
  "threshold": 0.5,
  "threshold_percent": 75.0,
  "skipped_members": 0
}
```

**字段说明**：
- `results`：按 `similarity` 降序排列，最多 `top_k` 条，只包含相似度 `>= threshold` 的成员；无人达标时为空数组 `[]`。
- `similarity` 为余弦相似度 `[-1, 1]`；`similarity_percent = (similarity + 1) * 50`（范围 `[0, 100]`）。
- `threshold` / `threshold_percent`：本次搜索实际生效的阈值（含默认阈值回退结果）。
- `skipped_members`：特征字节数与当前模型向量维度不一致（如换过模型或历史损坏数据）而被跳过的成员数量；正常情况为 `0`。

**错误**：`400`（参数错误、无脸/多脸、图片无效）、`404`（`library_id` 不存在）、`413`（文件过大）、`422`（`top_k`/`library_id` 非整数文本）、`503`（模型不可用）。

### 4.2 人脸搜索（JSON）

- `POST /api/search/json`
- **Content-Type**：`application/json`

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `library_id` | int \| null | 是（业务校验） | 目标人脸库 ID（schema 允许 null，但 `null`/缺省会返回 `400 library_id is required`） |
| `image` | string \| null | 二选一 | Base64 图片 |
| `file` | string \| null | 二选一 | 兼容性别名，同样接收 Base64 字符串（不是文件路径！）。`image` 和 `file` 只能传一个，同时传返回 `400` |
| `top_k` | int | 否 | 默认 `10`，范围 `1–1000` |
| `threshold` | float \| null | 否 | `[-1, 1]` |
| `threshold_percent` | float \| null | 否 | `[0, 100]`，与 `threshold` 互斥 |

> **注意**：`file` 字段容易误解——`/api/search/json` 是纯 JSON 接口，`file` 里放的也是 Base64 编码字符串，**不要传本地文件路径**（传路径会被当作 Base64 解码失败返回 `400`）。

**cURL**：
```bash
curl -X POST "http://localhost:8000/api/search/json" \
  -H "X-API-Key: $API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "library_id": 1,
    "image": "/9j/4AAQSkZJRg...",
    "top_k": 5,
    "threshold_percent": 75
  }'
```

**响应 `200`**：与 4.1 完全相同。

### 4.3 人脸搜索（Base64，URL 带 library_id）

- `POST /api/search/base64?library_id={library_id}`
- **Content-Type**：`application/json`

| 位置 | 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- | --- |
| Query | `library_id` | int | 是 | 目标人脸库 ID（Query 参数，不在 JSON body 里） |
| Body | `image` | string | 是 | Base64 图片 |
| Body | `top_k` | int | 否 | 默认 `10`，范围 `1–1000` |
| Body | `threshold` | float \| null | 否 | `[-1, 1]` |
| Body | `threshold_percent` | float \| null | 否 | `[0, 100]`，与 `threshold` 互斥 |

**cURL**：
```bash
curl -X POST "http://localhost:8000/api/search/base64?library_id=1" \
  -H "X-API-Key: $API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"image": "/9j/4AAQSkZJRg...", "top_k": 5, "threshold": 0.5}'
```

**响应 `200`**：与 4.1 完全相同。

**错误**：`422`（Query 缺少 `library_id` 或非整数）、`400`（图片/阈值错误）、`404`（库不存在）。

---

## 5. 人脸检测

检测图片中的**全部**人脸，不做身份比对，无人脸时返回空列表 `count: 0`（不会报 400）。不需要人脸库参数。

### 5.1 人脸检测（文件上传）

- `POST /api/detect`
- **Content-Type**：`multipart/form-data`

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `file` | file | 是 | 图片文件（jpg/jpeg/png/bmp，≤10MB） |

**cURL**：
```bash
curl -X POST "http://localhost:8000/api/detect" \
  -H "X-API-Key: $API_KEY" \
  -F "file=@/path/to/group.jpg"
```

**响应 `200`**：
```json
{
  "faces": [
    {
      "bbox": [120.5, 100.2, 260.4, 275.8],
      "landmarks": [[180.1, 150.2], [220.3, 151.0], [200.2, 175.5], [175.0, 210.1], [225.0, 209.8]],
      "score": 0.998
    }
  ],
  "count": 1
}
```

> 置信度字段名是 `score`。`bbox` 格式为 `[x1, y1, x2, y2]`。无脸时返回 `{"faces": [], "count": 0}`。

### 5.2 人脸检测（Base64）

- `POST /api/detect/base64`
- **Content-Type**：`application/json`

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `image` | string | 是 | Base64 图片字符串 |

**cURL**：
```bash
curl -X POST "http://localhost:8000/api/detect/base64" \
  -H "X-API-Key: $API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"image": "/9j/4AAQSkZJRg..."}'
```

**响应 `200`**：与 5.1 相同（字段为 `bbox` / `landmarks` / `score`）。

### 5.3 人脸关键点置信度检测（Deprecated）

- `POST /api/detect/confidence`
- **Content-Type**：`multipart/form-data`（参数 `file`）
- **已弃用**：保留用于向后兼容。与 `/api/detect` 的实际推理逻辑完全一致，**唯一区别是返回项里的分数键名是 `det_score` 而不是 `score`**（内部本来就是同一个检测分数，不存在额外的“置信度算法”）。

**cURL**：
```bash
curl -X POST "http://localhost:8000/api/detect/confidence" \
  -H "X-API-Key: $API_KEY" \
  -F "file=@/path/to/group.jpg"
```

**响应 `200`**：
```json
{
  "faces": [
    {
      "bbox": [120.5, 100.2, 260.4, 275.8],
      "landmarks": [[180.1, 150.2], [220.3, 151.0], [200.2, 175.5], [175.0, 210.1], [225.0, 209.8]],
      "det_score": 0.998
    }
  ],
  "count": 1
}
```

### 5.4 人脸关键点置信度检测 Base64（Deprecated）

- `POST /api/detect/confidence/base64`
- **Content-Type**：`application/json`（字段 `image`）
- **已弃用**：与 5.3 对应，返回项使用 `det_score`。

**cURL**：
```bash
curl -X POST "http://localhost:8000/api/detect/confidence/base64" \
  -H "X-API-Key: $API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"image": "/9j/4AAQSkZJRg..."}'
```

---

## 6. 人脸比对（1:1）

比较两张图片中的人脸是否为同一人。两张图片都必须各自**恰好包含 1 张人脸**。

- `POST /api/compare`
- **Content-Type**：`multipart/form-data`（文件在 Form，阈值参数在 **Query String**）

| 位置 | 参数 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- | --- |
| Form | `image1` | file | 是 | 第一张图片文件 |
| Form | `image2` | file | 是 | 第二张图片文件 |
| Query | `threshold` | float | 否 | 余弦阈值 `[-1, 1]`，缺省用 `config.yaml` 默认阈值（`0.5`） |
| Query | `threshold_percent` | float | 否 | 百分比阈值 `[0, 100]`，与 `threshold` 互斥 |

> 注意区分：`threshold` / `threshold_percent` 在 `/api/compare` 中是 **Query 参数**（放在 URL 上，不是 `-F` 表单字段）！用 `-F` 传会被忽略并采用默认阈值。

**cURL**：
```bash
curl -X POST "http://localhost:8000/api/compare?threshold_percent=75" \
  -H "X-API-Key: $API_KEY" \
  -F "image1=@/path/to/a.jpg" \
  -F "image2=@/path/to/b.jpg"
```

**响应 `200`**：
```json
{
  "cosine_similarity": 0.642,
  "similarity_percent": 82.1,
  "euclidean_distance": 0.8453,
  "is_same": true,
  "threshold": 0.5,
  "threshold_percent": 75.0
}
```

**字段说明**：
- `cosine_similarity`：两张图片 L2 归一化特征的点积（范围 `[-1, 1]`）。
- `similarity_percent`：`(cosine_similarity + 1) * 50`。
- `euclidean_distance`：单位向量间的欧氏距离，范围 `[0, 2]`（越小越相似）。
- `is_same`：布尔值，`cosine_similarity >= threshold`（与搜索判定边界完全一致）。

**错误**：`400`（任一图片无效/无脸/多脸，阈值非法或互斥参数同传）、`413`（图片或请求体过大）、`503`（模型不可用）。

---

## 7. 客户端调用示例

### Python（`requests`）

```python
import base64
import os
import requests

BASE_URL = "http://localhost:8000"
HEADERS = {"X-API-Key": os.environ["API_KEY"]}

# 1. 创建人脸库（JSON）
r = requests.post(f"{BASE_URL}/api/libraries", json={"name": "员工库", "description": "demo"}, headers=HEADERS, timeout=30)
r.raise_for_status()
lib_id = r.json()["id"]

# 2. 添加成员（multipart 文件上传）
with open("face.jpg", "rb") as f:
    r = requests.post(
        f"{BASE_URL}/api/libraries/{lib_id}/members",
        data={"name": "张三"},
        files={"file": ("face.jpg", f, "image/jpeg")},
        headers=HEADERS,
        timeout=60,
    )
r.raise_for_status()
member = r.json()
print("新增成员 record_id:", member["record_id"])

# 3. 搜索（multipart）
with open("query.jpg", "rb") as f:
    r = requests.post(
        f"{BASE_URL}/api/search",
        data={"library_id": lib_id, "top_k": 5, "threshold_percent": 75},
        files={"file": ("query.jpg", f, "image/jpeg")},
        headers=HEADERS,
        timeout=60,
    )
r.raise_for_status()
for item in r.json()["results"]:
    print(item["member_id"], item["name"], item["similarity"])

# 4. 人脸比对（阈值放 params / Query，不放 data）
with open("a.jpg", "rb") as f1, open("b.jpg", "rb") as f2:
    r = requests.post(
        f"{BASE_URL}/api/compare",
        params={"threshold": 0.5},
        files={"image1": ("a.jpg", f1, "image/jpeg"), "image2": ("b.jpg", f2, "image/jpeg")},
        headers=HEADERS,
        timeout=60,
    )
r.raise_for_status()
print("是否同一人:", r.json()["is_same"])
```

### cURL 快速串联

```bash
export API_KEY="你的随机密钥"

# 创建库
curl -s -X POST "http://localhost:8000/api/libraries" \
  -H "X-API-Key: $API_KEY" -H "Content-Type: application/json" \
  -d '{"name": "测试库"}'

# 添加成员
curl -s -X POST "http://localhost:8000/api/libraries/1/members" \
  -H "X-API-Key: $API_KEY" \
  -F "name=张三" -F "file=@face.jpg"

# 搜索
curl -s -X POST "http://localhost:8000/api/search" \
  -H "X-API-Key: $API_KEY" \
  -F "library_id=1" -F "top_k=5" -F "file=@query.jpg"

# 检测
curl -s -X POST "http://localhost:8000/api/detect" \
  -H "X-API-Key: $API_KEY" \
  -F "file=@group.jpg"
```
