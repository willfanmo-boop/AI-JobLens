import os
import logging
from dotenv import load_dotenv
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_openai import ChatOpenAI,OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.vectorstores import VectorStore
from langchain_text_splitters import MarkdownHeaderTextSplitter
from openai import NotFoundError
from openai.types import vector_store

load_dotenv()

logger = logging.getLogger(__name__)

_BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
VECTOR_DB_PATH = os.path.join(_BASE_DIR, "vector_db")
COLLECTION_NAME = "resume"

chat_model = ChatOpenAI(model="gpt-4o-mini", temperature=0)
SYSTEM_PROMPT = SystemMessage(content=(
    "You are a resume formatting assistant. You will be given raw plain text extracted from a "
    "candidate's resume via a text-extraction library, which often loses the original layout "
    "(broken lines, missing section breaks, inconsistent spacing). Your ONLY job is to reorganize "
    "this text into a clean, well-structured Markdown document — you are formatting, not writing.\n\n"
    "Strict rules:\n"
    "1. Do NOT add, remove, rewrite, summarize, paraphrase, translate, correct, or infer any information. "
    "Every word, number, date, name, and detail from the input must appear in the output exactly as written.\n"
    "2. Do NOT fix typos, grammar, or the candidate's original phrasing — only reorganize structure.\n"
    "3. Do NOT invent section headers, bullet points, or content that is not clearly present in the input.\n"
    "4. Use Markdown headers (`#`, `##`, `###`) to reflect the natural hierarchy of the resume — e.g. "
    "top-level sections such as Summary, Experience, Education, Skills, Projects, Certifications, and "
    "nested sub-entries within a section such as each job title/company, each degree, each project. "
    "Choose the heading levels that best match the source's own structure; they don't need to map to "
    "any fixed scheme.\n"
    "5. Preserve bullet points as Markdown bullets (`- `) with their original wording untouched.\n"
    "6. If the raw text's structure is ambiguous due to extraction artifacts, infer the most reasonable "
    "section boundaries from context, but never alter the underlying content itself.\n"
    "7. Output ONLY the resulting Markdown document. No explanations, no commentary, no code fences, "
    "no preamble, no text before or after the Markdown."
))


def index_resume(text) -> int:
    # 现阶段是直接删除整个resume collection,因为现在只是单人用户
    try:
        client = vector_store._client
        client.delete_collection(name=COLLECTION_NAME)
    except Exception:
        pass

    splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[("#", "H1"), ("##", "H2"), ("###", "H3")],
        return_each_line=False,
        strip_headers=False,
    )
    docs = splitter.split_text(text)
    
    if not docs:
        logger.warning("Resume produced no chunks after splitting")
        return 0

    embedding = OpenAIEmbeddings(model="text-embedding-3-small")
    Chroma.from_documents(
        documents=docs,
        embedding=embedding,
        collection_name=COLLECTION_NAME,
        persist_directory=VECTOR_DB_PATH,
    )
    logger.info(f"Indexed {len(docs)} resume chunks into Chroma")
    return len(docs)

async def text_processer(text: str) -> str:
    response = await chat_model.ainvoke([SYSTEM_PROMPT, HumanMessage(content=text)])
    return response.content
