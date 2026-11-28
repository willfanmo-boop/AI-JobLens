"""Chat assistant graph (Phase 3, ADR 0001). Compile once at startup with build_default_chat_graph."""
import logging

from langchain_openai import ChatOpenAI

from core.graph.classify import LLMClassifier
from core.graph.graph import build_chat_graph
from core.market.planner import answer_market_question

logger = logging.getLogger(__name__)

ANSWER_MODEL = "gpt-4o-mini"


async def _market(question: str) -> str:
    # a failed statistic should not fail the whole chat turn; generate reports it
    try:
        return await answer_market_question(question)
    except Exception as e:
        logger.exception("market analysis failed")
        return f"Error computing job market statistics: {e}"


def build_default_chat_graph():
    return build_chat_graph(classify=LLMClassifier(), llm=ChatOpenAI(model=ANSWER_MODEL), market=_market)
