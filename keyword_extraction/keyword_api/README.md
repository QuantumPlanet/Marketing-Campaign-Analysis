# 关键词提取 API

这是一个基于FastAPI的关键词提取服务，用于从输入文本中提取关键词。
该API会同时返回以下三种模型的关键词提取结果：
- TF-IDF
- TextRank
- KeyBERT
该服务主要用于与 dashboard 对接。用户可以输入一段文本，并指定想返回前几个关键词。

## 1. 项目结构
```text
KEYWORD_API/
├── main.py
├── models.py
├── preprocess.py
├── processed data.csv
├── requirements.txt
├── api_test.http
├── README.md
└── README_zh.md
```

## 2. 安装依赖
在项目文件夹下打开终端，运行：

```bash
pip install -r requirements.txt
```

如果缺少 NLTK 资源，请在 Python 中运行一次：

```python
from preprocess import download_nltk_resources
download_nltk_resources()
```

## 3. 启动 API
运行：

```bash
fastapi dev main.py
```

如果启动成功，可以通过以下地址访问：
- 根路径： http://127.0.0.1:8000
- 健康检查： http://127.0.0.1:8000/health
- 交互式文档： http://127.0.0.1:8000/docs


## 4. 接口说明
### GET `/`
用于检查 API 是否正在运行。
返回示例：
```json
{
  "message": "Keyword Extraction API is running"
}
```

### GET `/health`
用于健康检查。
返回示例：
```json
{
  "status": "ok"
}
```

### POST `/extract`
对单条输入文本同时使用三个模型进行关键词提取。

请求体：
```json
{
  "text": "This dress is very comfortable and soft. Great quality for the price.",
  "top_n": 5
}
```

返回示例：
```json
{
  "top_n": 5,
  "tfidf": [
    {
      "rank": 1,
      "keyword": "soft",
      "score": 0.44
    }
  ],
  "textrank": [
    {
      "rank": 1,
      "keyword": "great",
      "score": 0.29
    }
  ],
  "keybert": [
    {
      "rank": 1,
      "keyword": "dress comfortable",
      "score": 0.63
    }
  ]
}
```

## 5. 如何测试 API
### 使用 Swagger UI
打开：
```text
http://127.0.0.1:8000/docs
```
然后测试 `/extract` 接口。

### 使用 HTTP 测试文件
也可以使用项目中的 `api_test.http` 文件进行测试。

### Python 调用示例
```python
import requests

payload = {
    "text": "This dress is very comfortable and soft. Great quality for the price.",
    "top_n": 5
}

response = requests.post("http://127.0.0.1:8000/extract", json=payload)
print(response.json())
```


## 6. 与 Dashboard 对接说明
前端 / dashboard 可以通过向以下地址发送 POST 请求来调用该接口：

```text
http://127.0.0.1:8000/extract
```
