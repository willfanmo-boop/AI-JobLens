# python镜像的精简版,只包含了python必需的东西,很多编译工具都不包括,所以在后面我们需要主动安装
FROM python:3.11-slim

# 建立一个在容器中的目录,后期的内容都相对于这个路径
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends build-essential && rm -rf /var/lib/apt/lists/*

# 把uv这个工具本身拷进来,不需要额外安装
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

COPY pyproject.toml uv.lock ./

# 根据uv.lock精确安装依赖(--frozen表示不允许更新lock文件)
RUN uv sync --frozen --no-install-project

COPY . .

RUN uv sync --frozen

# 声明式端口
EXPOSE 8000

# 真正运行的指令
# 这边显示指定了host是 0.0.0.0 而不是localhost
# 是因为docker 容器内的网络和宿主机是隔离的
# localhost 只代表容器 itself
# 0.0.0.0 代表容器对外部暴露
CMD ["uv", "run", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000","--reload"]
