# ArcFace 人脸识别 API 接口文档

## 简介

本系统基于 ArcFace 深度学习模型，提供完整的人脸识别能力，包括人脸库管理、人脸搜索、人脸检测等功能。

- **API 地址**: http://localhost:8000
- **交互式文档**: http://localhost:8000/docs
- **Redoc 文档**: http://localhost:8000/redoc
- **认证**: 所有 `/api/*` 接口必须携带请求头 `X-API-Key: <API_KEY>`；`/` 与 `/health` 无需认证
- **大小限制**: 单个文件 ≤ 10MB（`config.yaml` 的 `upload.max_file_size`），整个请求体 ≤ 21MB，超限返回 `413`
- **限流**: 每个客户端 IP 每分钟 `RATE_LIMIT_PER_MINUTE`（默认 120）次 `/api/*` 请求，超限返回 `429`（按进程计数）

---

## 目录

1. [人脸库管理](#1-人脸库管理)
2. [库成员管理](#2-库成员管理)
3. [人脸搜索](#3-人脸搜索)
4. [人脸检测](#4-人脸检测)
5. [错误码说明](#5-错误码说明)

---

## 1. 人脸库管理

### 1.1 创建人脸库

创建一个新的人脸库，用于存储人脸特征向量。

**请求**

```http
POST /api/libraries
Content-Type: multipart/form-data
```

**参数**

| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| name | string | ✅ 是 | 人脸库名称，最大100字符 |
| description | string | ❌ 否 | 人脸库描述 |

**示例**

```bash
curl -X POST "http://localhost:8000/api/libraries" \
  -H "Content-Type: application/json" \
  -d '{"name": "员工库", "description": "公司员工人脸数据库"}'
```

**响应 200**

```json
{
  "id": 1,
  "name": "员工库",
  "description": "公司员工人脸数据库"
}
```

> 库对象只返回 `id`、`name`、`description`。

**响应 400** (名称已存在)

```json
{
  "detail": "Library name already exists"
}
```

---

### 1.2 获取人脸库列表

获取所有已创建的人脸库。

**请求**

```http
GET /api/libraries
```

**示例**

```bash
curl -X GET "http://localhost:8000/api/libraries"
```

**响应 200**

```json
[
  {
    "id": 1,
    "name": "员工库",
    "description": "公司员工人脸数据库"
  },
  {
    "id": 2,
    "name": "访客库",
    "description": "访客人脸数据库"
  }
]
```

---

### 1.3 获取人脸库详情

根据 ID 获取指定人脸库的详细信息。

**请求**

```http
GET /api/libraries/{library_id}
```

**参数**

| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| library_id | integer | ✅ 是 | 人脸库 ID |

**示例**

```bash
curl -X GET "http://localhost:8000/api/libraries/1"
```

**响应 200**

```json
{
  "id": 1,
  "name": "员工库",
  "description": "公司员工人脸数据库"
}
```

**响应 404** (库不存在)

```json
{
  "detail": "Library not found"
}
```

---

### 1.4 修改人脸库

更新.4 修改人人脸库的名称或描述。

**请求**

```http
PUT /api/libraries/{library_id}
Content-Type: multipart/form-data
```

**参数**

| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| library_id | integer | ✅ 是 | 人脸库 ID |
| name | string | ❌ 否 | 新名称 |
| description | string | ❌ 否 | 新描述 |

**示例**

```bash
curl -X PUT "http://localhost:8000/api/libraries/1" \
  -H "Content-Type: application/json" \
  -d '{"name": "新员工库"}'
```

**响应 200**

```json
{
  "id": 1,
  "name": "新员工库",
  "description": "公司员工人脸数据库",
  "created_at": "2026-02-27T10:00:00",
  "updated_at": "2026-02-27T12:00:00"
}
```

---

### 1.5 删除人脸库

删除指定的人脸库，同时删除该库下所有成员。

**请求**

```http
DELETE /api/libraries/{library_id}
```

**参数**

| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| library_id | integer | ✅ 是 | 人脸库 ID |

**示例**

```bash
curl -X DELETE "http://localhost:8000/api/libraries/1"
```

**响应 200**

```json
{
  "message": "Library deleted successfully"
}
```

---

## 2. 库成员管理

### 2.1 添加库成员 (文件上传)

上传人脸图片并添加到人脸库，系统自动提取特征向量。

**请求**

```http
POST /api/libraries/{library_id}/members
Content-Type: multipart/form-data
```

**参数**

| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| library_id | integer | ✅ 是 | 人脸库 ID |
| name | string | ✅ 是 | 成员姓名 |
| file | file | ✅ 是 | 人脸图片文件 |

**示例**

```bash
curl -X POST "http://localhost:8000/api/libraries/1/members" \
  -F "name=张三" \
  -F "file=@/path/to/face.jpg"
```

**响应 200**

```json
{
  "id": 1,
  "record_id": "550e8400-e29b-41d4-a716-446655440000",
  "name": "张三",
  "image_path": "uploads/550e8400-e29b-41d4-a716-446655440000.jpg",
  "face_info": {
    "bbox": [120, 80, 280, 320],
    "landmarks": [
      [150, 120],
      [230, 120],
      [190, 180],
      [160, 230],
      [220, 230]
    ],
    "det_score": 0.9989
  },
  "created_at": "2026-02-27T10:00:00"
}
```

**响应 400** (未检测到人脸)

```json
{
  "detail": "Face extraction failed: No face detected in: uploads/xxx.jpg"
}
```

---

### 2.2 添加库成员 (文件路径)

通过本地文件路径添加成员到人脸库。

**请求**

```http
POST /api/libraries/{library_id}/members/by-path
Content-Type: application/json
```

**参数**

| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| library_id | integer | ✅ 是 | 人脸库 ID |
| name | string | ✅ 是 | 成员姓名 |
| image_path | string | ✅ 是 | 本地图片路径 |

**示例**

```bash
curl -X POST "http://localhost:8000/api/libraries/1/members/by-path" \
  -H "X-API-Key: $API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"name": "张三", "image_path": "import/person1.jpg"}'
```

> **路径白名单**：`image_path` 必须位于 `IMPORT_DIRS` 指定的目录内（默认是项目下的 `import/`，
> 多个目录用 `:` 分隔）。目录之外的路径（包括 `..` 穿越和符号链接）返回 `403`；
> 目录内不存在的文件返回 `400`。

**响应 200**

```json
{
  "id": 1,
  "record_id": "0f2b1c7e-3a4d-4f5b-9c6d-7e8f9a0b1c2d",
  "name": "张三",
  "image_path": "uploads/6f1c2d3e-4a5b-4c6d-8e9f-0a1b2c3d4e5f.jpg",
  "face_info": {
    "bbox": [120, 80, 280, 320],
    "landmarks": [
      [150, 120],
      [230, 120],
      [190, 180],
      [160, 230],
      [220, 230]
    ],
    "det_score": 0.9989
  },
  "created_at": "2026-02-27T10:00:00"
}
```

---

### 2.3 分页查询库成员

获取指定人脸库中的所有成员，支持分页。

**请求**

```http
GET /api/libraries/{library_id}/members?page=1&page_size=10
```

**参数**

| 参数 | 类型 | 必填 | 默认值 | 说明 |
|------|------|------|--------|------|
| library_id | integer | ✅ 是 | - | 人脸库 ID |
| page | integer | ❌ 否 | 1 | 页码，从1开始 |
| page_size | integer | ❌ 否 | 10 | 每页数量，范围1-100 |

**示例**

```bash
curl -X GET "http://localhost:8000/api/libraries/1/members?page=1&page_size=10"
```

**响应 200**

```json
{
  "total": 50,
  "page": 1,
  "page_size": 10,
  "items": [
    {
      "id": 1,
      "record_id": "550e8400-e29b-41d4-a716-446655440000",
      "name": "张三",
      "image_path": "uploads/xxx.jpg",
      "created_at": "2026-02-27T10:00:00"
    },
    {
      "id": 2,
      "record_id": "660e8400-e29b-41d4-a716-446655440001",
      "name": "李四",
      "image_path": "uploads/yyy.jpg",
      "created_at": "2026-02-27T10:30:00"
    }
  ]
}
```

---

### 2.4 更新库成员

更新成员的姓名或重新上传人脸图片。

**请求**

```http
PUT /api/libraries/{library_id}/members/{member_id}
Content-Type: application/json
```

**参数**

| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| library_id | integer | ✅ 是 | 人脸库 ID |
| member_id | integer | ✅ 是 | 成员 ID |
| name | string | ❌ 否 | 新姓名 |
| image | string | ❌ 否 | 新人脸图片（Base64，可带 `data:image/jpeg;base64,` 前缀）|

**示例**

```bash
# 只更新姓名
curl -X PUT "http://localhost:8000/api/libraries/1/members/1" \
  -H "X-API-Key: $API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"name": "张三丰"}'

# 同时更新姓名和图片
curl -X PUT "http://localhost:8000/api/libraries/1/members/1" \
  -H "X-API-Key: $API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"name": "张三丰", "image": "data:image/jpeg;base64,..."}'
```

> 传入新图片时会先提取人脸特征，成功后才替换旧图片；提取失败返回 `400`，原图片与原特征保持不变。

**响应 200**

```json
{
  "id": 1,
  "name": "张三丰",
  "image_path": "uploads/new_xxx.jpg",
  "updated_at": "2026-02-27T12:00:00"
}
```

---

### 2.5 删除库成员

从人脸库中删除指定成员。

**请求**

```http
DELETE /api/libraries/{library_id}/members/{member_id}
```

**参数**

| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| library_id | integer | ✅ 是 | 人脸库 ID |
| member_id | integer | ✅ 是 | 成员 ID |

**示例**

```bash
curl -X DELETE "http://localhost:8000/api/libraries/1/members/1"
```

**响应 200**

```json
{
  "message": "Member deleted successfully"
}
```

---

### 2.6 根据 record_id 查询成员

根据 record_id 查询指定成员信息。

**请求**

```http
GET /api/libraries/{library_id}/members/by-record/{record_id}
```

**参数**

| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| library_id | integer | ✅ 是 | 人脸库 ID |
| record_id | string | ✅ 是 | 成员记录ID |

**示例**

```bash
curl -X GET "http://localhost:8000/api/libraries/1/members/by-record/550e8400-e29b-41d4-a716-446655440000"
```

**响应 200**

```json
{
  "id": 1,
  "record_id": "550e8400-e29b-41d4-a716-446655440000",
  "name": "张三",
  "image_path": "uploads/xxx.jpg",
  "created_at": "2026-02-27T10:00:00"
}
```

---

### 2.7 根据 record_id 删除成员

根据 record_id 删除指定成员。

**请求**

```http
DELETE /api/libraries/{library_id}/members/by-record/{record_id}
```

**参数**

| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| library_id | integer | ✅ 是 | 人脸库 ID |
| record_id | string | ✅ 是 | 成员记录ID |

**示例**

```bash
curl -X DELETE "http://localhost:8000/api/libraries/1/members/by-record/550e8400-e29b-41d4-a716-446655440000"
```

**响应 200**

```json
{
  "message": "Member deleted successfully"
}
```

---

### 2.8 添加库成员 (Base64)

通过 Base64 图片添加成员，适用于无法使用 multipart 文件上传的场景。

**请求**

```http
POST /api/libraries/{library_id}/members/base64
Content-Type: application/json
```

**参数**

| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| library_id | integer | ✅ 是 | 人脸库 ID |
| name | string | ✅ 是 | 成员姓名，1-100 字符 |
| image | string | ✅ 是 | Base64 图片，可带 `data:image/jpeg;base64,` 前缀 |

**示例**

```bash
curl -X POST "http://localhost:8000/api/libraries/1/members/base64" -H "X-API-Key: $API_KEY" -H "Content-Type: application/json" -d '{"name": "张三", "image": "data:image/jpeg;base64,..."}'
```

响应结构与 2.1 相同（`id`、`record_id`、`name`、`image_path`、`face_info`、`created_at`）。

---

## 3. 人脸搜索

### 3.1 人脸搜索

上传待检索人脸图片，在指定人脸库中查找相似的人脸。

**请求**

```http
POST /api/search
Content-Type: multipart/form-data
```

**参数**

| 参数 | 类型 | 必填 | 默认值 | 说明 |
|------|------|------|--------|------|
| library_id | integer | ✅ 是 | - | 搜索目标库 ID |
| file | file | ❌ 否 | - | 待搜索人脸图片（与 `image` 二选一）|
| image | string | ❌ 否 | - | Base64 图片（与 `file` 二选一）|
| top_k | integer | ❌ 否 | 10 | 返回前 k 个结果，范围 1-1000 |
| threshold | float | ❌ 否 | `threshold.cosine_similarity` | 余弦相似度阈值，范围 [-1, 1] |
| threshold_percent | float | ❌ 否 | - | 百分比阈值，范围 [0, 100]；不能与 `threshold` 同时传入 |

> 不传阈值时使用 `config.yaml` 的 `threshold.cosine_similarity`（默认 `0.5`）。
> 参数在推理前校验：`top_k` 或阈值越界返回 `400`，不会先做人脸提取。

**相似度阈值说明**

| 阈值范围 | 判定结果 |
|----------|----------|
| > 0.75 | 高度相似，同一人 |
| 0.5 - 0.75 | 中度相似，可能是同一人 |
| < 0.5 | 不相似，不同人 |

**示例**

```bash
curl -X POST "http://localhost:8000/api/search" \
  -F "library_id=1" \
  -F "file=@/path/to/search_face.jpg" \
  -F "top_k=5" \
  -F "threshold=0.5"
```

**响应 200**

```json
{
  "query_face": {
    "bbox": [120, 80, 280, 320],
    "landmarks": [
      [150, 120],
      [230, 120],
      [190, 180],
      [160, 230],
      [220, 230]
    ],
    "det_score": 0.9989
  },
  "results": [
    {
      "member_id": 1,
      "name": "张三",
      "similarity": 0.92,
      "similarity_percent": 96.0
    },
    {
      "member_id": 3,
      "name": "李四",
      "similarity": 0.65,
      "similarity_percent": 82.5
    }
  ],
  "threshold": 0.5,
  "threshold_percent": 75.0,
  "skipped_members": 0
}
```

**响应字段说明**

| 字段 | 说明 |
|------|------|
| query_face | 查询人脸的位置和关键点信息 |
| results | 搜索结果列表（按 `similarity` 降序，最多 `top_k` 条，只保留 `>= threshold` 的成员）|
| member_id | 匹配的成员 ID |
| name | 成员姓名 |
| similarity | 余弦相似度，范围 [-1, 1] |
| similarity_percent | 百分比形式，范围 [0, 100%] |
| threshold | 本次搜索实际使用的余弦阈值 |
| threshold_percent | 本次搜索实际使用的百分比阈值 |
| skipped_members | 因特征向量长度异常而被跳过的成员数 |

> 搜索按 `SEARCH_BATCH_SIZE`（默认 1000，或 `config.yaml` 的 `search.batch_size`）分批读取成员特征，
> 峰值内存与批次大小相关，结果与全量扫描一致。

---

### 3.2 人脸搜索 (JSON)

**请求**

```http
POST /api/search/json
Content-Type: application/json
```

**参数**

| 参数 | 类型 | 必填 | 默认值 | 说明 |
|------|------|------|--------|------|
| library_id | integer | ✅ 是 | - | 搜索目标库 ID |
| image | string | ✅ 是 | - | Base64 图片，可带 `data:image/jpeg;base64,` 前缀（也接受字段名 `file`）|
| top_k | integer | ❌ 否 | 10 | 返回前 k 个结果，范围 1-1000 |
| threshold | float | ❌ 否 | `threshold.cosine_similarity` | 余弦相似度阈值，范围 [-1, 1] |
| threshold_percent | float | ❌ 否 | - | 百分比阈值，范围 [0, 100]；不能与 `threshold` 同时传入 |

**示例**

```bash
curl -X POST "http://localhost:8000/api/search/json" -H "X-API-Key: $API_KEY" -H "Content-Type: application/json" -d '{"library_id": 1, "image": "data:image/jpeg;base64,...", "top_k": 5, "threshold_percent": 90}'
```

响应结构与 3.1 相同。

---

### 3.3 人脸搜索 (Base64)

**请求**

```http
POST /api/search/base64?library_id={library_id}
Content-Type: application/json
```

**参数**

| 参数 | 类型 | 必填 | 默认值 | 说明 |
|------|------|------|--------|------|
| library_id | integer | ✅ 是 | - | 搜索目标库 ID（Query 参数）|
| image | string | ✅ 是 | - | Base64 图片，可带 `data:image/jpeg;base64,` 前缀 |
| top_k | integer | ❌ 否 | 10 | 返回前 k 个结果，范围 1-1000 |
| threshold | float | ❌ 否 | `threshold.cosine_similarity` | 余弦相似度阈值，范围 [-1, 1] |
| threshold_percent | float | ❌ 否 | - | 百分比阈值，范围 [0, 100]；不能与 `threshold` 同时传入 |

**示例**

```bash
curl -X POST "http://localhost:8000/api/search/base64?library_id=1" -H "X-API-Key: $API_KEY" -H "Content-Type: application/json" -d '{"image": "data:image/jpeg;base64,...", "top_k": 5}'
```

响应结构与 3.1 相同。

---

## 4. 人脸检测

### 4.1 人脸检测

检测图片中的人脸位置和关键点。

**请求**

```http
POST /api/detect
Content-Type: multipart/form-data
```

**参数**

| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| file | file | ✅ 是 | 待检测图片 |

**示例**

```bash
curl -X POST "http://localhost:8000/api/detect" \
  -F "file=@/path/to/image.jpg"
```

**响应 200**

```json
{
  "faces": [
    {
      "bbox": [120, 80, 280, 320],
      "landmarks": [
        [150, 120],
        [230, 120],
        [190, 180],
        [160, 230],
        [220, 230]
      ],
      "score": 0.9989
    }
  ],
  "count": 1
}
```

**响应字段说明**

| 字段 | 说明 |
|------|------|
| faces | 检测到的人脸列表 |
| bbox | 人脸边界框 [x1, y1, x2, y2] |
| landmarks | 5个关键点坐标 |
| score | 检测置信度 |

---

### 4.2 人脸关键点置信度检测

检测人脸并返回每个关键点的置信度。

**请求**

```http
POST /api/detect/confidence
Content-Type: multipart/form-data
```

**参数**

| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| file | file | ✅ 是 | 待检测图片 |

**示例**

```bash
curl -X POST "http://localhost:8000/api/detect/confidence" \
  -F "file=@/path/to/image.jpg"
```

**响应 200**

```json
{
  "faces": [
    {
      "bbox": [120, 80, 280, 320],
      "det_score": 0.9989,
      "landmarks": [
        {
          "point": [150, 120],
          "confidence": 0.99
        },
        {
          "point": [230, 120],
          "confidence": 0.98
        },
        {
          "point": [190, 180],
          "confidence": 0.97
        },
        {
          "point": [160, 230],
          "confidence": 0.96
        },
        {
          "point": [220, 230],
          "confidence": 0.95
        }
      ]
    }
  ],
  "count": 1
}
```

**5个关键点说明**

| 关键点 | 位置 |
|--------|------|
| 0 | 左眼 |
| 1 | 右眼 |
| 2 | 鼻子 |
| 3 | 左边嘴角 |
| 4 | 右边嘴角 |

---

### 4.3 人脸关键点置信度检测 (base64)

通过 base64 编码的图片数据检测人脸并返回检测置信度，适用于无法使用 multipart 文件上传的场景（与 4.2 返回结构一致）。

**请求**

```http
POST /api/detect/confidence/base64
Content-Type: application/json
```

**参数**

| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| image | string | ✅ 是 | base64 编码的人脸图片，可带 `data:image/jpeg;base64,` 前缀（服务端自动去除） |

**示例**

```bash
curl -X POST "http://localhost:8000/api/detect/confidence/base64" \
  -H "Content-Type: application/json" \
  -d '{"image": "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQEAYABgAAD/2wBDA...（此处为图片 base64 数据）"}'
```

**响应 200**

```json
{
  "faces": [
    {
      "bbox": [120, 80, 280, 320],
      "det_score": 0.9989,
      "landmarks": [
        [150, 120],
        [230, 120],
        [190, 180],
        [160, 230],
        [220, 230]
      ]
    }
  ],
  "count": 1
}
```

**响应字段说明**

| 字段 | 说明 |
|------|------|
| faces | 检测到的人脸列表 |
| bbox | 人脸边界框 [x1, y1, x2, y2] |
| det_score | 检测置信度（0~1） |
| landmarks | 5 个关键点坐标 [[x, y], ...]，顺序同 4.2 |

---

### 4.4 人脸检测 (base64)

**请求**

```http
POST /api/detect/base64
Content-Type: application/json
```

**参数**

| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| image | string | ✅ 是 | Base64 图片，可带 `data:image/jpeg;base64,` 前缀 |

**示例**

```bash
curl -X POST "http://localhost:8000/api/detect/base64" -H "X-API-Key: $API_KEY" -H "Content-Type: application/json" -d '{"image": "data:image/jpeg;base64,..."}'
```

响应结构与 4.1 相同（`faces` + `count`）。

---

### 5.1 人脸比对

**请求**

```http
POST /api/compare
Content-Type: multipart/form-data
```

**参数**

| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| image1 | file | ✅ 是 | 第一张人脸图片 |
| image2 | file | ✅ 是 | 第二张人脸图片 |

**示例**

```bash
curl -X POST "http://localhost:8000/api/compare" \
  -H "X-API-Key: $API_KEY" \
  -F "image1=@/path/to/face1.jpg" \
  -F "image2=@/path/to/face2.jpg"
```

**响应 200**

```json
{
  "cosine_similarity": 0.8921,
  "similarity_percent": 94.51,
  "euclidean_distance": 0.73,
  "is_same": true,
  "threshold": 0.5
}
```

> 比对接口不支持按请求覆盖阈值，使用 `config.yaml` 的 `threshold.cosine_similarity`；
> `cosine_similarity >= threshold` 时 `is_same` 为 `true`。

## 5. 错误码说明

| HTTP 状态码 | 说明 |
|-------------|------|
| 200 | 请求成功 |
| 400 | 请求参数错误（非法 Base64、非图片内容、文件不存在等）|
| 401 | 缺少或错误的 `X-API-Key` |
| 403 | `image_path` 不在 `IMPORT_DIRS` 白名单内 |
| 404 | 资源不存在 |
| 413 | 文件或请求体超过大小限制 |
| 422 | 数据验证失败 |
| 429 | 请求过于频繁，超过 `RATE_LIMIT_PER_MINUTE` |
| 500 | 服务器内部错误 |

**常见错误信息**

| 错误信息 | 说明 | 解决方案 |
|----------|------|----------|
| Library not found | 人脸库不存在 | 检查 library_id 是否正确 |
| Member not found | 成员不存在 | 检查 member_id 是否正确 |
| No face detected | 未检测到人脸 | 确保图片中包含清晰的人脸 |
| Multiple faces detected | 检测到多个人脸 | 使用单人脸图片 |
| Library name already exists | 库名称已存在 | 使用不同的名称 |
| Image file not found | 图片文件不存在 | 检查文件路径是否正确 |
| Missing or invalid API key | 缺少或错误的 API Key | 在请求头加上 `X-API-Key` |
| image_path is outside the allowed import directories | 路径不在白名单内 | 把图片放到 `IMPORT_DIRS` 目录下 |
| File exceeds max size | 文件超过大小限制 | 压缩图片或调整 `upload.max_file_size` |
| Request body exceeds max size | 请求体超过大小限制 | 减小上传内容 |
| File is not a supported image format | 内容不是受支持的图片 | 使用 jpg/jpeg/png/bmp |
| Invalid base64 image | Base64 非法 | 检查编码与 padding |
| Empty base64 image | Base64 内容为空 | 传入非空图片 |
| top_k must be between 1 and 1000 | `top_k` 越界 | 传入 1-1000 的整数 |
| threshold must be between -1 and 1 | 余弦阈值越界 | 传入 [-1, 1] 之间的值 |
| threshold_percent must be between 0 and 100 | 百分比阈值越界 | 传入 [0, 100] 之间的值 |
| Provide either threshold or threshold_percent, not both | 两个阈值同时传入 | 只传其中一个 |

---

## 使用示例

### Python 请求示例

```python
import requests

HEADERS = {"X-API-Key": "your-api-key"}

# 1. 创建人脸库
resp = requests.post(
    "http://localhost:8000/api/libraries",
    headers=HEADERS,
    json={"name": "员工库", "description": "测试库"}
)
library_id = resp.json()["id"]

# 2. 添加成员
with open("face.jpg", "rb") as f:
    resp = requests.post(
        f"http://localhost:8000/api/libraries/{library_id}/members",
        headers=HEADERS,
        data={"name": "张三"},
        files={"file": f}
    )

# 3. 人脸搜索
with open("search.jpg", "rb") as f:
    resp = requests.post(
        "http://localhost:8000/api/search",
        headers=HEADERS,
        data={"library_id": library_id, "top_k": 5, "threshold": 0.5},
        files={"file": f}
    )
    print(resp.json())
```

### cURL 示例

```bash
# 创建人脸库
curl -X POST "http://localhost:8000/api/libraries" \
  -H "X-API-Key: $API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"name": "员工库"}'

# 添加成员
curl -X POST "http://localhost:8000/api/libraries/1/members" \
  -H "X-API-Key: $API_KEY" \
  -F "name=张三" \
  -F "file=@face.jpg"

# 人脸搜索
curl -X POST "http://localhost:8000/api/search" \
  -H "X-API-Key: $API_KEY" \
  -F "library_id=1" \
  -F "file=@search.jpg"

# 人脸检测
curl -X POST "http://localhost:8000/api/detect" \
  -H "X-API-Key: $API_KEY" \
  -F "file=@test.jpg"
```

---

## 技术栈

- **后端框架**: FastAPI
- **人脸识别**: InsightFace (ArcFace)
- **数据库**: PostgreSQL / SQLite
- **模型**: buffalo_l (512维特征向量)
