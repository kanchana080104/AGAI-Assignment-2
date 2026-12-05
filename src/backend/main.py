import logging
import os
import traceback
from contextlib import asynccontextmanager
from typing import Literal, Optional
import httpx
import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from src.a2a_specialist.client import A2ASpecialistClient
from src.backend.database import HelpdeskDatabase
from src.config.llm_factory import get_model_for_role
from src.graph.workflow import helpdesk_graph, rag_pipeline

load_dotenv()
logger = logging.getLogger("campus_helpdesk")

db = HelpdeskDatabase()
a2a_client = A2ASpecialistClient()


@asynccontextmanager
async def lifespan(app: FastAPI):
    rag_pipeline.ingest_documents()
    yield


app = FastAPI(title="Groq Campus Helpdesk API", version="1.0.0", lifespan=lifespan)


class EnquiryRequest(BaseModel):
    enquiry: str = Field(..., min_length=3)
    student_email: str = Field(..., min_length=5)
    trigger_n8n: bool = Field(default=False)


class ApprovalRequest(BaseModel):
    decision: Literal["APPROVED", "REJECTED"]
    edited_response: Optional[str] = None
    staff_notes: str = ""


@app.get("/health")
async def health():
    a2a_status = await a2a_client.check_health()
    return {
        "status": "ok",
        "llm_provider": os.getenv("LLM_PROVIDER", "groq"),
        "primary_model": get_model_for_role("default"),
        "indexed_chunks": rag_pipeline.collection.count(),
        "a2a_specialist": a2a_status,
    }


@app.post("/api/enquiry")
async def process_enquiry(req: EnquiryRequest):
    initial_state = {
        "enquiry": req.enquiry,
        "student_email": req.student_email,
        "category": "",
        "retrieved_evidence": [],
        "citations": [],
        "agent_outputs": {},
        "a2a_response": {},
        "conflict_status": False,
        "missing_evidence": False,
        "reviewer_verdict": "",
        "final_response": "",
        "human_approval_status": "PENDING_APPROVAL",
    }

    try:
        result_state = await helpdesk_graph.ainvoke(initial_state)
    except Exception as exc:
        logger.error("Workflow execution failed:\n%s", traceback.format_exc())
        raise HTTPException(
            status_code=500,
            detail=f"{type(exc).__name__}: {exc}",
        ) from exc

    record_id = db.insert_record(result_state)
    record = db.get_record(record_id)

    if req.trigger_n8n:
        n8n_url = os.getenv("N8N_WEBHOOK_URL", "").strip()
        if n8n_url:
            try:
                async with httpx.AsyncClient(timeout=10.0) as client:
                    await client.post(n8n_url, json=record)
            except Exception as exc:
                record["n8n_dispatch_error"] = str(exc)

    return record


@app.post("/api/enquiries/{record_id}/approve")
async def approve_or_reject(record_id: int, req: ApprovalRequest):
    existing = db.get_record(record_id)
    if not existing:
        raise HTTPException(status_code=404, detail="Enquiry record not found.")

    updated = db.update_approval(
        record_id=record_id,
        status=req.decision,
        edited_response=req.edited_response,
        staff_notes=req.staff_notes,
    )

    approval_webhook = os.getenv("N8N_APPROVAL_WEBHOOK_URL", "").strip()
    if approval_webhook:
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                await client.post(approval_webhook, json=updated)
        except Exception as exc:
            updated["n8n_approval_dispatch_error"] = str(exc)

    return updated


@app.post("/api/enquiries/{record_id}/email-verified")
async def mark_email_verified(record_id: int):
    existing = db.get_record(record_id)
    if not existing:
        raise HTTPException(status_code=404, detail="Enquiry record not found.")
    db.mark_email_verified(record_id)
    return {"id": record_id, "email_verified": True}


@app.get("/api/enquiries")
async def list_enquiries(limit: int = 50):
    return db.list_records(limit=limit)


if __name__ == "__main__":
    uvicorn.run(
        "src.backend.main:app",
        host=os.getenv("FASTAPI_HOST", "127.0.0.1"),
        port=int(os.getenv("FASTAPI_PORT", "8000")),
        reload=False,
    )