# server/routes/chat_router.py

from fastapi import APIRouter
from pydantic import BaseModel
from ..controller.chat_controller import process_chat

router = APIRouter()

class ChatRequest(BaseModel):
    message: str

@router.post("/chat")
def chat_endpoint(request: ChatRequest):
    return process_chat(request.message)