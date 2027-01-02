# test_images 示例图片说明

本目录存放 `face_recognition.py` 演示脚本使用的示例人脸图。

## 文件约定

| 文件 | 用途 |
|---|---|
| `person1.jpg` / `person2.jpg` | 1:1 比对演示（`demo_single_comparison`） |
| `person*.jpg` | 批量检索演示（`demo_batch_comparison`）中的图库底库 |
| `target.jpg` | 批量检索演示中的查询目标 |

运行：`python face_recognition.py`

## 图片来源与许可

示例图取自 [LFW (Labeled Faces in the Wild)](http://vis-www.cs.umass.edu/lfw/) 公开人脸数据集
（经由 HF 镜像 `vilsonrodrigues/lfw` 下载，许可证 Apache-2.0，允许再分发）。

- `person1.jpg` = LFW Robert_Blake_0001.jpg
- `person2.jpg` = LFW Robert_Blake_0002.jpg（与 person1 同人，预期判定 Same Person: True）
- `person3.jpg` = LFW Dennis_Kucinich_0002.jpg（异人，预期不匹配）
- `target.jpg`  = LFW Robert_Blake_0005.jpg（与 person1/person2 同人）

## 注意

请勿将真实个人人脸照片提交到本仓库——人脸属于敏感生物特征数据。
