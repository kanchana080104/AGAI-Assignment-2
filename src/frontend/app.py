import os
import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

API_BASE = os.getenv("FASTAPI_BASE_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="Groq Campus Helpdesk Assistant", layout="wide")
st.title("Groq-Powered Campus Helpdesk Assistant")

# Sidebar System Health
with st.sidebar:
    st.header("System Telemetry")
    try:
        health = requests.get(f"{API_BASE}/health", timeout=4).json()
        st.success(f"Backend: Online ({health.get('llm_provider').upper()})")
        st.info(f"Model: {health.get('primary_model')}")
        st.write(f"Indexed Chunks: **{health.get('indexed_chunks')}**")
        a2a = health.get("a2a_specialist", {})
        if a2a.get("connected"):
            st.success(f"A2A Specialist: Connected ({a2a.get('agent_name')})")
        else:
            st.error(f"A2A Specialist: Offline ({a2a.get('error', 'unreachable')})")
    except Exception as exc:
        st.error(f"FastAPI Backend Offline: {exc}")

tab_student, tab_staff = st.tabs(["Student Enquiry Portal", "Staff Review & Approval Queue"])

with tab_student:
    st.subheader("Submit a Campus Policy Enquiry")
    with st.form("enquiry_form"):
        student_email = st.text_input("Student Email Address", placeholder="student@university.edu")
        enquiry = st.text_area(
            "Your Question (Attendance, Examinations, Fees, or Library)",
            placeholder="e.g., What is the minimum attendance required to sit for end-semester exams?",
            height=110,
        )
        trigger_n8n = st.checkbox("Forward execution result to n8n automation webhook", value=True)
        submitted = st.form_submit_button("Submit Enquiry")

    if submitted:
        if not student_email.strip() or not enquiry.strip():
            st.warning("Please enter both your email and question.")
        else:
            with st.spinner("Running RAG retrieval, CrewAI agents, and A2A specialist audit via Groq..."):
                resp = requests.post(
                    f"{API_BASE}/api/enquiry",
                    json={
                        "enquiry": enquiry,
                        "student_email": student_email,
                        "trigger_n8n": trigger_n8n,
                    },
                    timeout=90,
                )
            if resp.status_code == 200:
                data = resp.json()
                st.session_state["latest_result"] = data
            else:
                st.error(f"API Error {resp.status_code}: {resp.text}")

    if "latest_result" in st.session_state:
        res = st.session_state["latest_result"]
        st.divider()

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Enquiry Category", res["category"])
        col2.metric("Reviewer Verdict", res["reviewer_verdict"])
        col3.metric("A2A Status", res["a2a_response"].get("status", "UNKNOWN"))
        col4.metric("Approval Status", res["human_approval_status"])

        if res["conflict_status"]:
            st.warning(
                f"**Conflict Warning:** {res['agent_outputs'].get('reviewer_agent_output', {}).get('conflict_details', 'Conflicting circular detected.')}"
            )
        if res["missing_evidence"]:
            st.error("**Missing Evidence Warning:** Official policy documents did not cover this enquiry.")

        st.subheader("Generated Answer")
        st.write(res["final_response"])

        st.subheader("Supporting Document Citations")
        if res["citations"]:
            for c in res["citations"]:
                st.markdown(f"- `{c}`")
        else:
            st.write("No citations matched threshold.")

        with st.expander("Retrieved Evidence Passages"):
            for p in res["retrieved_evidence"]:
                st.markdown(
                    f"**{p['source']}** | Page {p['page']} | {p['section']} (Similarity: {p['similarity']})"
                )
                st.code(p["content"], language="text")

        with st.expander("CrewAI & A2A Specialist Execution Trace"):
            st.markdown("**1. Enquiry Agent Output:**")
            st.write(res["agent_outputs"].get("enquiry_agent_output", ""))
            st.markdown("**2. Policy Specialist Agent Output:**")
            st.write(res["agent_outputs"].get("policy_agent_output", ""))
            st.markdown("**3. Response Reviewer Agent JSON:**")
            st.json(res["agent_outputs"].get("reviewer_agent_output", {}))
            st.markdown("**4. Separate-Process A2A Specialist Assessment:**")
            st.json(res["a2a_response"])

with tab_staff:
    st.subheader("Enquiry History & Human-in-the-Loop Approval")
    if st.button("Refresh Queue"):
        st.rerun()

    try:
        records = requests.get(f"{API_BASE}/api/enquiries", timeout=10).json()
    except Exception:
        records = []

    for item in records:
        header = (
            f"#{item['id']} | [{item['category']}] {item['enquiry'][:75]} "
            f"— Status: {item['human_approval_status']} | IMAP Verified: {item['email_verified']}"
        )
        with st.expander(header, expanded=(item["human_approval_status"] == "PENDING_APPROVAL")):
            st.write(f"**Student Email:** {item['student_email']}")
            st.write(f"**Created At:** {item['created_at']}")
            st.write(f"**Conflict Flag:** {item['conflict_status']} | **Missing Evidence:** {item['missing_evidence']}")

            edited_text = st.text_area(
                "Response Text (Editable before approval)",
                value=item["final_response"],
                key=f"resp_{item['id']}",
                height=140,
            )
            staff_notes = st.text_input(
                "Staff Audit Notes",
                value=item.get("staff_notes", ""),
                key=f"notes_{item['id']}",
            )

            c_app, c_rej = st.columns(2)
            if c_app.button("Approve & Dispatch Email", key=f"app_{item['id']}"):
                r = requests.post(
                    f"{API_BASE}/api/enquiries/{item['id']}/approve",
                    json={
                        "decision": "APPROVED",
                        "edited_response": edited_text,
                        "staff_notes": staff_notes,
                    },
                    timeout=15,
                )
                if r.status_code == 200:
                    st.success("Approved! Dispatched to n8n email & IMAP verification workflow.")
                    st.rerun()

            if c_rej.button("Reject Response", key=f"rej_{item['id']}"):
                r = requests.post(
                    f"{API_BASE}/api/enquiries/{item['id']}/approve",
                    json={
                        "decision": "REJECTED",
                        "edited_response": edited_text,
                        "staff_notes": staff_notes,
                    },
                    timeout=15,
                )
                if r.status_code == 200:
                    st.warning("Marked as REJECTED.")
                    st.rerun()