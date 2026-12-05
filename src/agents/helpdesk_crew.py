import json
from typing import Any, Dict, List
from crewai import Agent, Crew, Process, Task
from src.config.llm_factory import get_crewai_llm


class HelpdeskCrewRunner:
    """Three-agent sequential CrewAI pipeline powered exclusively by Groq."""

    def __init__(self) -> None:
        self.enquiry_llm = get_crewai_llm(role="enquiry", temperature=0.0)
        self.policy_llm = get_crewai_llm(role="policy", temperature=0.1)
        self.reviewer_llm = get_crewai_llm(role="reviewer", temperature=0.0)

    def run(self, enquiry: str, retrieved_passages: List[Dict[str, Any]]) -> Dict[str, Any]:
        evidence_block = "\n\n".join(
            [
                f"[Source: {p['source']} | Page: {p['page']} | Section: {p['section']} | Circular: {p['is_circular']}]\n{p['content']}"
                for p in retrieved_passages
            ]
        ) or "NO RELEVANT EVIDENCE RETRIEVED."

        enquiry_agent = Agent(
            role="Campus Enquiry Classifier",
            goal="Accurately classify student enquiries into Attendance, Examinations, Fees, Library, or Out-of-Scope.",
            backstory="Senior student affairs triage officer trained to categorize academic and administrative queries.",
            llm=self.enquiry_llm,
            verbose=False,
            allow_delegation=False,
        )

        policy_agent = Agent(
            role="University Policy Specialist",
            goal="Draft an accurate, evidence-grounded answer strictly citing document names, pages, and sections.",
            backstory="University regulatory analyst who never fabricates rules and flags policy supersessions.",
            llm=self.policy_llm,
            verbose=False,
            allow_delegation=False,
        )

        reviewer_agent = Agent(
            role="Compliance & Evidence Reviewer",
            goal="Verify that every claim in the draft response is backed by retrieved passages, detect conflicts, and output strict JSON.",
            backstory="Quality assurance auditor ensuring zero hallucinations and explicit conflict escalation.",
            llm=self.reviewer_llm,
            verbose=False,
            allow_delegation=False,
        )

        classify_task = Task(
            description=(
                f"Analyze this student enquiry:\n'{enquiry}'\n\n"
                "Classify it into exactly one category from: "
                "[Attendance, Examinations, Fees, Library, Out-of-Scope]. "
                "Briefly state the core policy question."
            ),
            expected_output="Category name and 1-sentence summary of the student's question.",
            agent=enquiry_agent,
        )

        draft_task = Task(
            description=(
                f"Using ONLY the retrieved evidence below, answer the student's enquiry: '{enquiry}'.\n\n"
                f"RETRIEVED EVIDENCE:\n{evidence_block}\n\n"
                "Rules:\n"
                "1. Cite exact document names, page numbers, and section headers.\n"
                "2. If a newer circular conflicts with an older policy, explicitly explain both rules and note that the newer circular supersedes the older rule.\n"
                "3. If evidence is missing, explicitly state that official policy records do not cover this question."
            ),
            expected_output="Evidence-grounded policy answer with inline document and section citations.",
            agent=policy_agent,
            context=[classify_task],
        )

        review_task = Task(
            description=(
                f"Audit the Policy Specialist's draft against the RETRIEVED EVIDENCE:\n{evidence_block}\n\n"
                "Return ONLY a valid JSON object (no markdown fences) with keys:\n"
                '  "category": one of ["Attendance", "Examinations", "Fees", "Library", "Out-of-Scope"],\n'
                '  "verdict": one of ["APPROVED", "CONFLICT_DETECTED", "MISSING_EVIDENCE", "NEEDS_HUMAN_REVIEW"],\n'
                '  "conflict_detected": boolean,\n'
                '  "conflict_details": string explaining any conflict or empty string,\n'
                '  "final_answer": refined, polite student-facing answer with exact citations.'
            ),
            expected_output="Strict JSON object with category, verdict, conflict_detected, conflict_details, and final_answer.",
            agent=reviewer_agent,
            context=[classify_task, draft_task],
        )

        crew = Crew(
            agents=[enquiry_agent, policy_agent, reviewer_agent],
            tasks=[classify_task, draft_task, review_task],
            process=Process.sequential,
            verbose=False,
        )

        raw_result = str(crew.kickoff()).strip()
        cleaned = raw_result.removeprefix("```json").removeprefix("```").removesuffix("```").strip()

        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError:
            parsed = {
                "category": "Out-of-Scope",
                "verdict": "NEEDS_HUMAN_REVIEW",
                "conflict_detected": False,
                "conflict_details": "Reviewer JSON parse fallback triggered.",
                "final_answer": raw_result,
            }

        return {
            "enquiry_agent_output": str(classify_task.output),
            "policy_agent_output": str(draft_task.output),
            "reviewer_agent_output": parsed,
        }