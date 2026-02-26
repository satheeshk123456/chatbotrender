# server/controller/chat_controller.py

from ..model.predictor import get_answer

def process_chat(message: str):
    reply = get_answer(message)
    return {"reply": reply}