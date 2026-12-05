import pytest
import httpx
from src.config.llm_factory import get_langchain_llm, get_crewai_llm
from src.rag.vector_store import CampusRAGPipeline
from src.a2a_specialist.client import A2ASpecialistClient


def test_llm_factory_no_gemini():
    lc_llm = get_langchain_llm("default")
    crew_llm = get_crewai_llm("enquiry")
    assert "groq" in type(lc_llm).__name__.lower()
    assert crew_llm.model.startswith("groq/")


def test_rag_categories_and_conflicts():
    rag = CampusRAGPipeline()
    count = rag.ingest_documents(force_reingest=True)
    assert count > 0

    # 1. Conflict check (Attendance 2025 vs Circular 2026)
    att = rag.retrieve("What is the minimum attendance percentage required for exams?")
    assert att["missing_evidence"] is False
    assert att["potential_conflict"] is True

    # 2. Genuine policy retrieval across remaining categories
    lib = rag.retrieve("How many books can an undergraduate student borrow from the library?")
    assert lib["missing_evidence"] is False
    assert any("library_rules_2025.txt" in c for c in lib["citations"])

    fee = rag.retrieve("What is the late fine per day for overdue semester tuition fees?")
    assert fee["missing_evidence"] is False
    assert any("fee_policy_2025.txt" in c for c in fee["citations"])

    exam = rag.retrieve("What is the fee and deadline for answer script revaluation?")
    assert exam["missing_evidence"] is False
    assert any("exam_regulations_2025.txt" in c for c in exam["citations"])

    # 3. Missing evidence checks (unrelated topics even with overlapping words like 'campus'/'fee')
    missing_parking = rag.retrieve("What is the parking fee for electric scooters on campus?")
    assert missing_parking["missing_evidence"] is True
    assert missing_parking["passages"] == []

    missing_hostel = rag.retrieve("What are the curfew timings for the boys hostel swimming pool?")
    assert missing_hostel["missing_evidence"] is True


@pytest.mark.asyncio
async def test_a2a_and_fastapi_end_to_end():
    a2a = A2ASpecialistClient()
    health = await a2a.check_health()
    if not health["connected"]:
        pytest.skip("Start A2A specialist server on port 8001 before running live E2E test.")

    async with httpx.AsyncClient(base_url="http://127.0.0.1:8000", timeout=90.0) as client:
        # 1. Library category (normal path)
        lib_res = await client.post(
            "/api/enquiry",
            json={
                "enquiry": "How many books can an undergraduate student borrow and for how many days?",
                "student_email": "student@example.com",
                "trigger_n8n": False,
            },
        )
        assert lib_res.status_code == 200, f"Backend error: {lib_res.text}"
        lib_data = lib_res.json()
        assert lib_data["category"] == "Library"
        assert lib_data["a2a_response"]["status"] == "CONNECTED"

        # 2. Conflicting circular path -> PENDING_APPROVAL
        att_res = await client.post(
            "/api/enquiry",
            json={
                "enquiry": "What is the minimum attendance requirement and medical condonation threshold?",
                "student_email": "student@example.com",
                "trigger_n8n": False,
            },
        )
        assert att_res.status_code == 200, f"Backend error: {att_res.text}"
        att_data = att_res.json()
        assert att_data["conflict_status"] is True
        assert att_data["human_approval_status"] == "PENDING_APPROVAL"

        # 3. Human approval endpoint
        app_res = await client.post(
            f"/api/enquiries/{att_data['id']}/approve",
            json={"decision": "APPROVED", "staff_notes": "Verified Fall 2026 circular."},
        )
        assert app_res.status_code == 200, f"Approval error: {app_res.text}"
        assert app_res.json()["human_approval_status"] == "APPROVED"