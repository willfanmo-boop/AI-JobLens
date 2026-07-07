from fastapi import APIRouter, UploadFile, File, HTTPException
from core.rag.resume_indexer import index_resume,text_processer
import fitz,docx

ALLOWED_TYPES = {
      "application/pdf",
      "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
}

router = APIRouter(prefix="/resume", tags=["resume"])
@router.post("/upload")
async def upload_resume(file: UploadFile = File(...)):
    # 接收从前端上传的resume,进行下一步处理
    fileType =  file.content_type
    if fileType not in ALLOWED_TYPES:
        raise HTTPException(status_code=400, detail="Unsupported file type")
    if fileType == "application/pdf":
        content = await file.read()
        with fitz.open(stream=content, filetype="pdf") as doc:
            plainText = "\n".join(page.get_text() for page in doc)
        mdText = await text_processer(plainText)
        return index_resume(mdText)
    elif fileType == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
        doc = docx.Document(file)
        text_list = [para.text for para in doc.paragraphs]
        plainText = "\n".join(text_list)
        mdText = await text_processer(plainText)
        return index_resume(mdText)

