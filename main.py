"""
WhatsApp Support Assistant
==========================
Stack:
  - Twilio WhatsApp API  — receive & send WhatsApp messages
  - FastAPI              — webhook server
  - LangChain            — RAG chain + conversation memory
  - HuggingFace          — local LLM (Flan-T5) + embeddings
  - FAISS                — vector store for support docs

Quick start:
  1. pip install -r requirements.txt
  2. Copy .env.example → .env and fill in your Twilio credentials
  3. python main.py
  4. Expose localhost with: ngrok http 8000
  5. Set webhook URL in Twilio console:
       https://<ngrok-id>.ngrok.io/whatsapp/webhook
"""

import os
import logging
from functools import lru_cache
from typing import Dict

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, Form, Request, HTTPException
from fastapi.responses import PlainTextResponse
from twilio.request_validator import RequestValidator
from twilio.rest import Client as TwilioClient

from chain import build_support_chain, build_vector_store, load_llm
from memory_store import get_or_create_memory

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

app = FastAPI(title="WhatsApp Support Assistant")

# ── Twilio credentials ──────────────────────────────────────────────────────
TWILIO_ACCOUNT_SID = os.environ["TWILIO_ACCOUNT_SID"]
TWILIO_AUTH_TOKEN  = os.environ["TWILIO_AUTH_TOKEN"]
TWILIO_WHATSAPP_NUMBER = os.environ["TWILIO_WHATSAPP_NUMBER"]  # e.g. whatsapp:+14155238886

twilio_client    = TwilioClient(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)
twilio_validator = RequestValidator(TWILIO_AUTH_TOKEN)

# ── Build the AI chain once at startup ─────────────────────────────────────
@lru_cache(maxsize=1)
def get_chain():
    log.info("Loading vector store…")
    vs = build_vector_store()
    log.info("Loading LLM…")
    llm = load_llm()
    log.info("Building RAG chain…")
    return build_support_chain(vs, llm)


# ── Webhook ──────────────────────────────────────────────────────────────────
@app.post("/whatsapp/webhook", response_class=PlainTextResponse)
async def whatsapp_webhook(
    request: Request,
    From: str = Form(...),
    Body: str = Form(...),
    NumMedia: str = Form(default="0"),
):
    # --- Validate the request is genuinely from Twilio ---
    url        = str(request.url)
    form_data  = dict(await request.form())
    signature  = request.headers.get("X-Twilio-Signature", "")

    if not twilio_validator.validate(url, form_data, signature):
        log.warning("Invalid Twilio signature from %s", request.client.host)
        raise HTTPException(status_code=403, detail="Invalid Twilio signature")

    sender_number = From  # e.g. "whatsapp:+919876543210"
    message_text  = Body.strip()
    log.info("Incoming from %s: %s", sender_number, message_text[:80])

    if not message_text:
        return "ok"

    # --- Per-user conversation memory ---
    memory = get_or_create_memory(sender_number)
    chain  = get_chain()

    # --- Generate AI reply ---
    try:
        history = memory.messages
        reply = chain.invoke({"question": message_text, "chat_history": history})
        if isinstance(reply, dict):
            reply = reply.get("answer", str(reply))
        reply = reply.strip()
        memory.add_user_message(message_text)
        memory.add_ai_message(reply)
    except Exception as exc:
        log.error("Chain error: %s", exc, exc_info=True)
        reply = "Sorry, I'm having trouble right now. Please try again or email support@example.com."

    log.info("Reply to %s: %s", sender_number, reply[:80])

    # --- Send reply via Twilio ---
    send_whatsapp_message(to=sender_number, body=reply)

    # Twilio ignores the body of a 200 response for webhook,
    # but returning "ok" keeps logs clean.
    return "ok"


def send_whatsapp_message(to: str, body: str):
    """Send a WhatsApp message via Twilio."""
    # Twilio limits messages to 1600 chars; split if needed
    chunks = [body[i:i+1500] for i in range(0, len(body), 1500)]
    for chunk in chunks:
        twilio_client.messages.create(
            from_=TWILIO_WHATSAPP_NUMBER,
            to=to,
            body=chunk,
        )


# ── Health check ─────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {"status": "ok"}


# ── Entrypoint ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)
