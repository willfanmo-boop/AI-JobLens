import io
from fastapi import APIRouter, UploadFile, File, HTTPException, Depends
from sqlalchemy.ext.asyncio import AsyncSession
from core.rag.resume_indexer import index_resume,text_processer
import fitz,docx
from db.crud import save_resume, get_resume
from db.session import get_db
from api.deps import get_identity, Identity

ALLOWED_TYPES = {
      "application/pdf",
      "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
}

router = APIRouter(prefix="/resume", tags=["resume"])
@router.post("/upload")
async def upload_resume(file: UploadFile = File(...),db: AsyncSession = Depends(get_db),identity: Identity = Depends(get_identity)):
    # 接收从前端上传的resume,进行下一步处理
    fileType =  file.content_type
    fileName = file.filename
    if fileType not in ALLOWED_TYPES:
        raise HTTPException(status_code=400, detail="Unsupported file type")
    if fileType == "application/pdf":
        content = await file.read()
        with fitz.open(stream=content, filetype="pdf") as doc:
            plainText = "\n".join(page.get_text() for page in doc)
        mdText = await text_processer(plainText)
    elif fileType == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
        content = await file.read()
        doc = docx.Document(io.BytesIO(content))
        text_list = [para.text for para in doc.paragraphs]
        plainText = "\n".join(text_list)
        mdText = await text_processer(plainText)
    chunks = index_resume(mdText,identity)
    await save_resume(identity,fileName, mdText, chunks,db)
    return chunks

@router.get("/status")
# returns: { name, chunks, updated_at }
async def resume_status(db: AsyncSession = Depends(get_db),identity: Identity = Depends(get_identity)):
    resume = await get_resume(identity,db)
    if not resume:
        raise HTTPException(status_code=404, detail="Resume not found")
    return {"name": resume.name,"chunks":resume.chunks, "updated_at":resume.updated_at}


