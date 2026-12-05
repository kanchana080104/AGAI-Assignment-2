import json
import os
import uvicorn
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from a2a.server.apps import A2AStarletteApplication
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.tasks import InMemoryTaskStore
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.types import AgentCapabilities, AgentCard, AgentSkill
from a2a.utils import new_agent_text_message
from src.config.llm_factory import get_langchain_llm

load_dotenv()


class PolicyComplianceSpecialistExecutor(AgentExecutor):
    """Official A2A AgentExecutor running Groq-backed regulatory conflict & edge-case analysis."""

    def __init__(self) -> None:
        self.llm = get_langchain_llm(role="specialist", temperature=0.0)

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        user_input = context.get_user_input()
        system_prompt = (
            "You are an independent Campus Regulatory & Conflict Resolution Specialist accessed via A2A protocol. "
            "Analyze the enquiry, retrieved evidence, and preliminary CrewAI output. "
            "Determine: (1) whether a regulatory conflict or superseding circular exists, "
            "(2) whether evidence is insufficient, and (3) whether human staff sign-off is mandatory. "
            "Respond strictly in JSON with keys: specialist_assessment (str), requires_human_approval (bool), "
            "conflict_confirmed (bool), missing_evidence_confirmed (bool)."
        )
        response = await self.llm.ainvoke(
            [
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_input),
            ]
        )
        await event_queue.enqueue_event(new_agent_text_message(str(response.content)))

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        await event_queue.enqueue_event(
            new_agent_text_message(json.dumps({"status": "cancelled"}))
        )


def build_a2a_app():
    host = os.getenv("A2A_HOST", "127.0.0.1")
    port = int(os.getenv("A2A_PORT", "8001"))
    base_url = os.getenv("A2A_BASE_URL", f"http://{host}:{port}")

    agent_card = AgentCard(
        name="Campus Policy Compliance Specialist",
        description="Independent A2A specialist service for regulatory conflict resolution and escalation auditing.",
        url=base_url,
        version="1.0.0",
        defaultInputModes=["text"],
        defaultOutputModes=["text"],
        capabilities=AgentCapabilities(streaming=False),
        skills=[
            AgentSkill(
                id="policy_conflict_audit",
                name="Policy Conflict & Exception Audit",
                description="Audits superseding university circulars, missing evidence, and escalation criteria.",
                tags=["compliance", "policy", "campus-helpdesk"],
            )
        ],
    )

    request_handler = DefaultRequestHandler(
        agent_executor=PolicyComplianceSpecialistExecutor(),
        task_store=InMemoryTaskStore(),
    )

    return A2AStarletteApplication(
        agent_card=agent_card,
        http_handler=request_handler,
    ).build()


app = build_a2a_app()

if __name__ == "__main__":
    uvicorn.run(
        "src.a2a_specialist.server:app",
        host=os.getenv("A2A_HOST", "127.0.0.1"),
        port=int(os.getenv("A2A_PORT", "8001")),
        reload=False,
    )