from typing import Optional, List
from pydantic import BaseModel


class Chunk(BaseModel):
    content: Optional[str] = None
    theme: Optional[str] = None


class OCRResponse(BaseModel):
    markdown_chunks: List[Chunk]
