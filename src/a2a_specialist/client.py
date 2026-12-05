import json
import os
import re
from typing import Any, Dict
from uuid import uuid4
import httpx
from a2a.client import A2ACardResolver, A2AClient
from a2a.types import MessageSendParams, SendMessageRequest


def _extract_json_object(raw_text: str) -> Dict[str, Any]:
    """Safely extract the first JSON object even if the LLM wraps it in prose or fences."""
    cleaned = raw_text.strip()
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if not match:
        raise ValueError(f"No JSON object found in A2A specialist response: {raw_text[:200]}")
    return json.loads(match.group(0))


def _extract_text_from_a2a_result(dumped: Dict[str, Any]) -> str:
    """Handle both direct Message responses and Task-wrapped responses in a2a-sdk 0.3.x."""
    result_obj = dumped.get("result", {})
    if not isinstance(result_obj, dict):
        return ""

    # Case 1: Direct Message response (result.parts)
    candidate_parts = list(result_obj.get("parts", []))

    # Case 2: Task response with status.message.parts
    status_msg = result_obj.get("status", {}).get("message", {})
    if isinstance(status_msg, dict):
        candidate_parts.extend(status_msg.get("parts", []))

    # Case 3: Task response with artifacts[].parts
    for artifact in result_obj.get("artifacts", []):
        if isinstance(artifact, dict):
            candidate_parts.extend(artifact.get("parts", []))

    texts = [
        part.get("text", "")
        for part in candidate_parts
        if isinstance(part, dict) and part.get("kind") == "text"
    ]
    return "\n".join(t for t in texts if t).strip()


class A2ASpecialistClient:
    """Official A2A SDK client communicating with the separate-process A2A specialist."""

    def __init__(self) -> None:
        self.base_url = os.getenv("A2A_BASE_URL", "http://127.0.0.1:8001")

    async def check_health(self) -> Dict[str, Any]:
        try:
            async with httpx.AsyncClient(timeout=5.0) as http_client:
                resolver = A2ACardResolver(httpx_client=http_client, base_url=self.base_url)
                card = await resolver.get_agent_card()
                return {
                    "connected": True,
                    "agent_name": card.name,
                    "version": card.version,
                    "url": self.base_url,
                }
        except Exception as exc:
            return {
                "connected": False,
                "error": str(exc),
                "url": self.base_url,
            }

    async def consult_specialist(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        try:
            async with httpx.AsyncClient(timeout=45.0) as http_client:
                resolver = A2ACardResolver(httpx_client=http_client, base_url=self.base_url)
                agent_card = await resolver.get_agent_card()
                client = A2AClient(httpx_client=http_client, agent_card=agent_card)

                send_params = MessageSendParams(
                    message={
                        "role": "user",
                        "parts": [{"kind": "text", "text": json.dumps(payload)}],
                        "messageId": uuid4().hex,
                    }
                )
                request = SendMessageRequest(id=str(uuid4()), params=send_params)
                response = await client.send_message(request)
                dumped = response.model_dump(mode="json", exclude_none=True)

                text_out = _extract_text_from_a2a_result(dumped)
                parsed = _extract_json_object(text_out)
                return {
                    "status": "CONNECTED",
                    "agent_card_name": agent_card.name,
                    **parsed,
                }
        except Exception as exc:
            return {
                "status": "UNAVAILABLE",
                "error": str(exc),
                "specialist_assessment": f"A2A specialist fallback triggered ({exc}); escalating to human review.",
                "requires_human_approval": True,
                "conflict_confirmed": False,
                "missing_evidence_confirmed": False,
            }