"""市场分析使用的技能词表。

A 个技能在一条职位中最多只计算一次。系统优先从清洗后的职位文本中识别技能，
如果没有清洗文本，再使用职位描述。普通模式不区分大小写；带有 CASE_SENSITIVE
标记的模式必须区分大小写。Go、R、C 等过短或容易误匹配的名称，只在类似
“Python, Go, Rust”这样的列表语境中匹配。

新增技能时只需要修改 SKILLS，其他识别逻辑不需要改动。
"""
import re
from functools import lru_cache

CASE_SENSITIVE = "cs:"
# a skill name must not be glued to other identifier characters
_L = r"(?<![A-Za-z0-9+#_])"
_R = r"(?![A-Za-z0-9+#_])"
# list-like context for ambiguous short names: preceded by , / ( or followed by , / )
_LIST = r"(?:(?<=[,/(]\s)|(?<=[,/(]))X(?=\s?[,/)])|(?:(?<=[,/(]\s)|(?<=[,/(]))X{_R}|{_L}X(?=\s?[,/)])"


def _list_only(name: str) -> str:
    return CASE_SENSITIVE + _LIST.replace("X", re.escape(name)).replace("{_R}", _R).replace("{_L}", _L)


# canonical name -> (category, patterns). Plain patterns get word boundaries added.
SKILLS: dict[str, tuple[str, list[str]]] = {
    # languages
    "Python": ("language", ["python"]),
    "Java": ("language", ["java"]),
    "JavaScript": ("language", ["javascript", "ecmascript"]),
    "TypeScript": ("language", ["typescript"]),
    "C++": ("language", [r"c\+\+", "cpp"]),
    "C#": ("language", [r"c#", r"\.net c#"]),
    "C": ("language", [_list_only("C")]),
    "Go": ("language", ["golang", _list_only("Go")]),
    "Rust": ("language", [CASE_SENSITIVE + _L + "Rust" + _R]),
    "Kotlin": ("language", ["kotlin"]),
    "Swift": ("language", [CASE_SENSITIVE + _L + "Swift" + _R, "swiftui"]),
    "Scala": ("language", ["scala"]),
    "Ruby": ("language", ["ruby"]),
    "PHP": ("language", ["php"]),
    "R": ("language", [_list_only("R")]),
    "SQL": ("language", ["sql"]),
    "Bash/Shell": ("language", ["bash", "shell scripting", "shell script"]),
    "Verilog/VHDL": ("language", ["verilog", "systemverilog", "vhdl"]),
    "MATLAB": ("language", ["matlab"]),
    # frontend
    "React": ("frontend", [CASE_SENSITIVE + _L + r"React(?:\.js|JS)?" + r"(?! Native| to | quickly)" + _R, "reactjs"]),
    "Angular": ("frontend", ["angular"]),
    "Vue": ("frontend", ["vue", r"vue\.js", "vuejs"]),
    "Next.js": ("frontend", [r"next\.js", "nextjs"]),
    "HTML/CSS": ("frontend", ["html", "css", "html5", "css3"]),
    "React Native": ("frontend", ["react native"]),
    "Flutter": ("frontend", ["flutter"]),
    # backend frameworks
    "Node.js": ("backend", [r"node\.js", "nodejs"]),
    ".NET": ("backend", [r"\.net", "asp.net", r"\.net core"]),
    "Spring": ("backend", ["spring boot", "spring framework", "spring mvc"]),
    "Django": ("backend", ["django"]),
    "Flask": ("backend", ["flask"]),
    "FastAPI": ("backend", ["fastapi"]),
    "GraphQL": ("backend", ["graphql"]),
    "REST APIs": ("backend", ["restful", "rest api", "rest apis", "rest services", CASE_SENSITIVE + _L + "REST" + _R]),
    "gRPC": ("backend", ["grpc"]),
    "Microservices": ("backend", ["microservices", "microservice"]),
    # data stores
    "PostgreSQL": ("database", ["postgresql", "postgres"]),
    "MySQL": ("database", ["mysql"]),
    "SQL Server": ("database", ["sql server", "mssql", "t-sql"]),
    "Oracle": ("database", ["oracle"]),
    "MongoDB": ("database", ["mongodb", "mongo"]),
    "Redis": ("database", ["redis"]),
    "Elasticsearch": ("database", ["elasticsearch", "opensearch"]),
    "Cassandra": ("database", ["cassandra"]),
    "DynamoDB": ("database", ["dynamodb"]),
    "NoSQL": ("database", ["nosql"]),
    # cloud & infra
    "AWS": ("cloud", ["aws", "amazon web services"]),
    "Azure": ("cloud", ["azure"]),
    "GCP": ("cloud", ["gcp", "google cloud"]),
    "Docker": ("devops", ["docker", "containers", "containerization"]),
    "Kubernetes": ("devops", ["kubernetes", "k8s", "eks", "aks", "gke"]),
    "Terraform": ("devops", ["terraform"]),
    "Ansible": ("devops", ["ansible"]),
    "CI/CD": ("devops", ["ci/cd", "ci / cd", "continuous integration", "continuous delivery",
                         "continuous deployment"]),
    "Jenkins": ("devops", ["jenkins"]),
    "GitHub Actions": ("devops", ["github actions"]),
    "Git": ("devops", ["git"]),
    "Linux": ("devops", ["linux", "unix"]),
    "Observability": ("devops", ["observability", "prometheus", "grafana", "datadog", "splunk"]),
    # data engineering
    "Spark": ("data", ["spark", "pyspark"]),
    "Kafka": ("data", ["kafka"]),
    "Airflow": ("data", ["airflow"]),
    "dbt": ("data", ["dbt"]),
    "Snowflake": ("data", ["snowflake"]),
    "Databricks": ("data", ["databricks"]),
    "BigQuery": ("data", ["bigquery"]),
    "Hadoop": ("data", ["hadoop", "hive"]),
    "ETL": ("data", ["etl", "elt", "data pipelines", "data pipeline"]),
    "pandas": ("data", ["pandas"]),
    "Tableau": ("data", ["tableau"]),
    "Power BI": ("data", ["power bi", "powerbi"]),
    "Excel": (
        "data",
        ["microsoft excel", "ms excel", "advanced excel", CASE_SENSITIVE + _L + "Excel" + r"(?! (?:at|in))" + _R],
    ),
    # ML / AI
    "Machine Learning": ("ai", ["machine learning", "ml"]),
    "Deep Learning": ("ai", ["deep learning", "neural networks", "neural network"]),
    "LLMs": ("ai", ["llm", "llms", "large language models", "large language model", "genai",
                    "generative ai", "gen ai"]),
    "RAG": ("ai", ["rag", "retrieval-augmented generation", "retrieval augmented generation"]),
    "NLP": ("ai", ["nlp", "natural language processing"]),
    "Computer Vision": ("ai", ["computer vision", "opencv"]),
    "PyTorch": ("ai", ["pytorch", "torch"]),
    "TensorFlow": ("ai", ["tensorflow", "keras"]),
    "scikit-learn": ("ai", ["scikit-learn", "sklearn"]),
    "LangChain": ("ai", ["langchain", "langgraph", "llamaindex"]),
    "MLOps": ("ai", ["mlops", "mlflow", "kubeflow", "sagemaker", "vertex ai"]),
    # practices
    "Agile": ("practice", ["agile", "scrum", "kanban"]),
    "Testing": ("practice", ["unit testing", "test automation", "automated testing", "tdd",
                             "integration testing", "selenium", "pytest", "junit", "cypress",
                             "playwright"]),
    "System Design": ("practice", ["system design", "distributed systems", "scalable systems"]),
    "Security": ("practice", ["cybersecurity", "application security", "oauth", "owasp",
                              "security best practices"]),
    # other platforms
    "Salesforce": ("platform", ["salesforce", "apex"]),
    "SAP": ("platform", ["sap"]),
    "Embedded": ("platform", ["embedded systems", "embedded software", "embedded c", "firmware", "rtos", "fpga"]),
}

CATEGORIES = sorted({c for c, _ in SKILLS.values()})
CATEGORY_HELP = {
    "language": "programming languages",
    "frontend": "frontend / mobile frameworks (React, Angular, Vue, Flutter)",
    "backend": "backend frameworks and API styles (Node.js, Spring, Django, REST, microservices)",
    "database": "databases and data stores",
    "cloud": "cloud providers (AWS, Azure, GCP)",
    "devops": "containers, CI/CD, infrastructure as code, Linux, monitoring",
    "data": "data engineering and BI tools (Spark, Kafka, Airflow, Snowflake, Tableau)",
    "ai": "machine learning, LLM and AI tooling",
    "practice": "engineering practices (Agile, testing, system design, security)",
    "platform": "business platforms and embedded (Salesforce, SAP, firmware/FPGA)",
}
assert set(CATEGORY_HELP) == set(CATEGORIES)


def _compile(pattern: str) -> re.Pattern:
    # 普通模式自动加边界，避免把 "java" 错误匹配到 "javascript" 中。
    # 特殊模式由词表自行提供边界或上下文规则。
    if pattern.startswith(CASE_SENSITIVE):
        return re.compile(pattern[len(CASE_SENSITIVE):])
    return re.compile(_L + pattern + _R, re.IGNORECASE)


@lru_cache(maxsize=1)
def compiled() -> dict[str, list[re.Pattern]]:
    # 编译结果只缓存一份，因为技能词表在进程运行期间不会变化。
    return {name: [_compile(p) for p in pats] for name, (_, pats) in SKILLS.items()}


def resolve(name: str) -> str | None:
    """把用户输入的技能名称映射为标准名称，例如 ``k8s`` -> ``Kubernetes``。"""
    low = name.strip().lower()
    # 先按标准名称匹配，保证用户输入 "Python" 时直接得到规范写法。
    for canon in SKILLS:
        if canon.lower() == low:
            return canon
    # 再按所有技能的识别模式匹配别名或缩写。
    for canon, pats in compiled().items():
        if any(p.fullmatch(name.strip()) or p.fullmatch(low) for p in pats):
            return canon
    return None


def skills_in(text: str) -> set[str]:
    # 返回集合而不是列表，确保同一个技能在一条职位中只出现一次。
    return {name for name, pats in compiled().items() if any(p.search(text) for p in pats)}
