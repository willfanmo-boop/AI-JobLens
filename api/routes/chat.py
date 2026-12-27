"""Chat endpoints: a message runs the chat graph (core/graph/graph.py) over the session's history.

Per chat request it logs at INFO (#25): the session, how many earlier messages it has, the Active
Resume (its id, `processing` while an upload is indexed, or `none`) and the message truncated;
the full message only at DEBUG. When the graph returns it logs the graph's total duration.
"""
import json
import logging
import time
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Request
from langchain_core.messages import HumanMessage, messages_from_dict
from sqlalchemy.ext.asyncio import AsyncSession

from api.deps import get_identity
from api.schemas import ChatRequest, ChatResponse, HistoryResponse, MessageRecord
from core.graph.retrieval import MilvusRetriever
from core.graph.state import ActiveResume, ChatContext
from core.logging_config import elapsed_ms, truncate
from core.rag.resume_indexer import owner_id
from db.crud import (
    delete_all_sessions,
    delete_session,
    get_all_sessions,
    get_latest_resume,
    get_resume,
    get_session,
    save_history,
)
from db.session import get_db

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/chat", tags=["chat"])

@router.post("", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    http_request: Request,
    db: AsyncSession = Depends(get_db),
    identity=Depends(get_identity),
):

    # Send a message to the AI Career Assistant
    session_id = request.session_id if request.session_id else str(uuid4())

    # 这边肯定要改,现在是没有一个db的查找, 但是我们再后期肯定是需要的
    # 这边是根据前端返回的内容,然后提取session-id,并且在db中查找是否存在
    db_session = await get_session(db, session_id, identity)
    if db_session and db_session.message_json:
        # 这边我获取的是db_session的json格式,但是Langchain不支持JSON格式
        # json.loads()把json转换成python格式, messages_from_dict转换成LangChain的格式
        history = messages_from_dict(json.loads(db_session.message_json))
    else:
        history = []
    earlier_messages = len(history)

    history.append(HumanMessage(content=request.message))

    try:
        # 这边用一个Result的格式接收AI的AIMessage, 上传最近10条对话内容
        # result是这样格式的
        # 此时 result 的格式：
        # result = {
        #     "input": "你好",
        #     "messages": [
        #         HumanMessage(content="你好"),  # 列表第 0 个元素
        #         AIMessage(content="你也好！很高兴为你服务。", additional_kwargs={},
        #                   response_metadata={'token_usage': {'total_tokens': 20}, 'model_name': 'gpt-4o'},
        #                   id='run-12345')
        #     ]
        # }
        active = await get_resume(identity, db)
        latest = None if active else await get_latest_resume(identity, db)
        state = http_request.app.state
        ctx = ChatContext(
            retriever=MilvusRetriever(state.embedder, state.milvus, owner_id(identity),
                                      active.id if active else None),
            resume=ActiveResume(id=active.id, content=active.content or "") if active else None,
            resume_processing=latest is not None and latest.status == "processing",
        )
        logger.info("chat request: session=%s history=%d active_resume=%s message=%r", session_id,
                    earlier_messages, _active_resume_label(active, ctx.resume_processing),
                    truncate(request.message))
        logger.debug("chat message in full: %r", request.message)
        # the graph is compiled once at startup (main.py lifespan)
        started = time.perf_counter()
        result = await state.chat_graph.ainvoke({"messages": history[-10:]}, context=ctx)
        logger.info("chat graph finished in %dms", elapsed_ms(started))
        ai_message = result["messages"][-1]
        history.append(ai_message)
        title = history[0].content[:20]

        await save_history(db, session_id, identity, title, history)
        return ChatResponse(response=ai_message.content, session_id=session_id)
    except Exception as e:
        logger.exception("chat request failed (session_id=%s)", session_id)
        history.pop()
        raise HTTPException(status_code=500, detail=str(e)) from e

def _active_resume_label(active, processing: bool) -> str:
    """The Active Resume as the request line names it: its id, `processing` or `none`."""
    if active:
        return active.id
    return "processing" if processing else "none"


@router.get("/sessions")
async def list_sessions(db: AsyncSession = Depends(get_db), identity = Depends(get_identity)):
    sessions = await get_all_sessions(db, identity)
    result = []
    for s in sessions:
        raw_message = messages_from_dict(json.loads(s.message_json)) if s.message_json else []
        messages = [
            {"role" : "human" if isinstance(m, HumanMessage) else "ai", "content": m.content }
            for m in raw_message
        ]
        result.append({
            "session_id": s.id,
            "title": s.title or "New Chat",
            "messages": messages,
            "updated_at": int(s.updated_at.timestamp() * 1000),  # ms epoch, compared with Date.now() by the chat page
        })
    return {"sessions": result}


@router.delete("/sessions")
async def clear_all_sessions(db: AsyncSession = Depends(get_db), identity = Depends(get_identity)):
    deleted = await delete_all_sessions(db, identity)
    return {"message": f"{deleted} sessions cleared"}


@router.get("/{session_id}/history", response_model=HistoryResponse)
async def get_history(session_id: str, db: AsyncSession = Depends(get_db), identity = Depends(get_identity)):
    session = await get_session(db, session_id, identity)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    raw_message = []
    if session.message_json:
        raw_message = messages_from_dict(json.loads(session.message_json))
    messages = [
        MessageRecord(
            role="human" if isinstance(message, HumanMessage) else "ai",
            content=message.content,
        )
        for message in raw_message
    ]
    return HistoryResponse(session_id=session_id, messages=messages)


@router.delete("/{session_id}")
async def clear_session(session_id: str, db: AsyncSession = Depends(get_db), identity = Depends(get_identity)):
    flag = await delete_session(session_id, db, identity)
    if not flag:
        raise HTTPException(status_code=404, detail="Session not found")
    return {"message": f"Session '{session_id}' cleared"}
