"""
CodeAlpha - FAQ Chatbot
FastAPI backend that serves the chatbot API and a simple chat UI.
"""

import os
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

from chatbot import FAQChatbot

app = FastAPI(title="CodeAlpha FAQ Chatbot")
bot = FAQChatbot()


class ChatRequest(BaseModel):
    message: str


@app.post("/api/chat")
def chat(payload: ChatRequest):
    result = bot.get_response(payload.message)
    return result


@app.get("/api/faqs")
def list_faqs():
    """Expose the full FAQ list, e.g. for a 'browse all questions' view."""
    return bot.faqs


FRONTEND_DIR = os.path.join(os.path.dirname(__file__), "static")
app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")


@app.get("/")
def serve_index():
    return FileResponse(os.path.join(FRONTEND_DIR, "index.html"))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
