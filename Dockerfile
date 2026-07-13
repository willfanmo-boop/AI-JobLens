# python镜像的精简版,只包含了python必需的东西,很多编译工具都不包括,所以在后面我们需要主动安装
FROM python:3.11-slim

# 建立一个在容器中的目录,后期的内容都相对于这个路径
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends build-essential && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

# --no-cache-dir 是不使用pip的下载缓存
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# 声明式端口
EXPOSE 8000

# 真正运行的指令
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000","--reload"]
