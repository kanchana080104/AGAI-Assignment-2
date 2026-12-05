import asyncio
from typing import Any, Dict, List, Literal, TypedDict
from langgraph.graph import END, START, StateGraph
from src.rag.vector_store import CampusRAGPipeline
from src.agents.helpdesk_crew import HelpdeskCrewRunner
from src.a2a_specialist.client import A2ASpecialistClient


class HelpdeskState(TypedDict):
    enquiry: str
    student_email: str
    category: str
    retrieved_evidence: List[Dict[str, Any]]
    citations: List[str]
    agent_outputs: Dict[str, Any]
    a2a_response: Dict[str, Any]
    conflict_status: bool
    missing_evidence: bool
    reviewer_verdict: str
    final_response: str
    human_approval_status: str  # AUTO_APPROVED | PENDING_APPROVAL | APPROVED | REJECTED


rag_pipeline = CampusRAGPipeline()
crew_runner = HelpdeskCrewRunner()
a2a_client = A2ASpecialistClient()


def retrieve_node(state: HelpdeskState) -> Dict[str, Any]:
    rag_res = rag_pipeline.retrieve(state["enquiry"], top_k=4)
    return {
        "retrieved_evidence": rag_res["passages"],
        "citations": rag_res["citations"],
        "missing_evidence": rag_res["missing_evidence"],
        "conflict_status": rag_res["potential_conflict"],
    }


async def crewai_node(state: HelpdeskState) -> Dict[str, Any]:
    # Run synchronous CrewAI/LiteLLM kickoff in a worker thread so Uvicorn's event loop is not blocked
    crew_out = await asyncio.to_thread(
        crew_runner.run, state["enquiry"], state["retrieved_evidence"]
    )
    rev = crew_out["reviewer_agent_output"]
    return {
        "category": rev.get("category", "Out-of-Scope"),
        "agent_outputs": crew_out,
        "reviewer_verdict": rev.get("verdict", "NEEDS_HUMAN_REVIEW"),
        "conflict_status": bool(state["conflict_status"] or rev.get("conflict_detected", False)),
        "final_response": rev.get("final_answer", ""),
    }


async def a2a_specialist_node(state: HelpdeskState) -> Dict[str, Any]:
    payload = {
        "enquiry": state["enquiry"],
        "category": state["category"],
        "retrieved_evidence": state["retrieved_evidence"],
        "reviewer_verdict": state["reviewer_verdict"],
        "conflict_status": state["conflict_status"],
        "missing_evidence": state["missing_evidence"],
        "draft_response": state["final_response"],
    }
    a2a_res = await a2a_client.consult_specialist(payload)
    conflict_final = bool(state["conflict_status"] or a2a_res.get("conflict_confirmed", False))
    missing_final = bool(state["missing_evidence"] or a2a_res.get("missing_evidence_confirmed", False))
    return {
        "a2a_response": a2a_res,
        "conflict_status": conflict_final,
        "missing_evidence": missing_final,
    }


def route_outcome(
    state: HelpdeskState,
) -> Literal["missing_evidence_handler", "conflict_handler", "human_escalation", "normal_response"]:
    if state["missing_evidence"] or state["reviewer_verdict"] == "MISSING_EVIDENCE":
        return "missing_evidence_handler"
    if state["conflict_status"] or state["reviewer_verdict"] == "CONFLICT_DETECTED":
        return "conflict_handler"
    if (
        state["reviewer_verdict"] == "NEEDS_HUMAN_REVIEW"
        or state["a2a_response"].get("requires_human_approval", False)
        or state["a2a_response"].get("status") != "CONNECTED"
    ):
        return "human_escalation"
    return "normal_response"


def normal_response_node(state: HelpdeskState) -> Dict[str, Any]:
    return {"human_approval_status": "AUTO_APPROVED"}


def missing_evidence_node(state: HelpdeskState) -> Dict[str, Any]:
    notice = (
        "Notice: No official university policy document covers this request. "
        "Your enquiry has been queued for Campus Administrative Staff review.\n\n"
    )
    return {
        "final_response": notice + state["final_response"],
        "human_approval_status": "PENDING_APPROVAL",
    }


def conflict_handler_node(state: HelpdeskState) -> Dict[str, Any]:
    specialist_note = state["a2a_response"].get("specialist_assessment", "")
    banner = (
        f"[Policy Conflict Notice — A2A Specialist Audit]: {specialist_note}\n"
        "Because superseding circulars apply, this response requires staff verification before final dispatch.\n\n"
    )
    return {
        "final_response": banner + state["final_response"],
        "human_approval_status": "PENDING_APPROVAL",
    }


def human_escalation_node(state: HelpdeskState) -> Dict[str, Any]:
    return {
        "final_response": "[Escalated to Human Staff for Approval]\n\n" + state["final_response"],
        "human_approval_status": "PENDING_APPROVAL",
    }


def build_helpdesk_graph():
    builder = StateGraph(HelpdeskState)
    builder.add_node("retrieve", retrieve_node)
    builder.add_node("crewai", crewai_node)
    builder.add_node("a2a_specialist", a2a_specialist_node)
    builder.add_node("normal_response", normal_response_node)
    builder.add_node("missing_evidence_handler", missing_evidence_node)
    builder.add_node("conflict_handler", conflict_handler_node)
    builder.add_node("human_escalation", human_escalation_node)

    builder.add_edge(START, "retrieve")
    builder.add_edge("retrieve", "crewai")
    builder.add_edge("crewai", "a2a_specialist")
    builder.add_conditional_edges(
        "a2a_specialist",
        route_outcome,
        {
            "normal_response": "normal_response",
            "missing_evidence_handler": "missing_evidence_handler",
            "conflict_handler": "conflict_handler",
            "human_escalation": "human_escalation",
        },
    )
    builder.add_edge("normal_response", END)
    builder.add_edge("missing_evidence_handler", END)
    builder.add_edge("conflict_handler", END)
    builder.add_edge("human_escalation", END)

    return builder.compile()


helpdesk_graph = build_helpdesk_graph()