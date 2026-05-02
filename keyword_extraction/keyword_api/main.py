from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from models import extract_all_keywords

app = FastAPI(title="Keyword Extraction API")

# Allow dashboard / frontend to call this API from a browser
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ExtractRequest(BaseModel):
    text: str
    top_n: int = Field(default=10, ge=1, le=30)


@app.get("/")
def root():
    return {"message": "Keyword Extraction API is running"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/extract")
def extract_keywords(req: ExtractRequest):
    return extract_all_keywords(req.text, req.top_n)