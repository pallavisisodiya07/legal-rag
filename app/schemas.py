from typing import List
from pydantic import BaseModel


class UploadResponse(BaseModel):
    doc_id: str
    filename: str
    num_chunks: int


class QueryRequest(BaseModel):
    doc_id: str
    question: str


class SourceModel(BaseModel):
    index: int
    text: str
    score: float


class QueryResponse(BaseModel):
    answer: str
    abstained: bool
    sources: List[SourceModel]
    disclaimer: str
