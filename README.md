# Campus Helpdesk Assistant (Groq + CrewAI + LangGraph + A2A + FastAPI + Streamlit + n8n)

A production-ready, multi-agent **Campus Helpdesk Assistant** powered by **Groq** (`openai/gpt-oss-20b`), **CrewAI**, **LangGraph**, **ChromaDB** (CPU-based RAG), the **A2A (Agent-to-Agent) Protocol**, **FastAPI**, **Streamlit**, and **n8n** workflow automation with **SMTP email dispatch and IMAP receipt verification**.

## Table of Contents

 1. [System Architecture](#1-system-architecture)

 2. [Prerequisites](#2-prerequisites)

 3. [Project Directory Structure](#3-project-directory-structure)

 4. [Step 1: Virtual Environment & Dependency Setup (Windows 11)](#4-step-1-virtual-environment--dependency-setup-windows-11)

 5. [Step 2: Environment Configuration (`.env`)](#5-step-2-environment-configuration-env)

 6. [Step 3: Centralized Groq LLM Factory (`src/config/llm_factory.py`)](#6-step-3-centralized-groq-llm-factory-srcconfigllm_factorypy)

 7. [Step 4: CPU-Based RAG Pipeline (`src/rag/vector_store.py`)](#7-step-4-cpu-based-rag-pipeline-srcragvector_storepy)

 8. [Step 5: Starting the Core Services (A2A, FastAPI, Streamlit)](#8-step-5-starting-the-core-services-a2a-fastapi-streamlit)

 9. [Step 6: Running the Automated Pytest Verification Suite](#9-step-6-running-the-automated-pytest-verification-suite)

10. [Step 7: Complete n8n Automation & IMAP Verification Setup](#10-step-7-complete-n8n-automation--imap-verification-setup)

11. [Step 8: End-to-End Testing & Verification](#11-step-8-end-to-end-testing--verification)

12. [Troubleshooting Guide](#12-troubleshooting-guide)

## 1. System Architecture

```
Student / Staff UI (Streamlit :8501)
        │
        ▼
FastAPI Backend (:8000) ◄──────────────────────────┐
        │                                          │
        ▼                                          │
LangGraph Workflow Engine                          │
  ├── 1. ChromaDB RAG Retrieval (all-MiniLM-L6-v2) │
  ├── 2. CrewAI Sequential Multi-Agent Pipeline    │
  │      ├── Enquiry Classifier Agent              │
  │      ├── Policy Retrieval & Synthesis Agent    │
  │      └── Quality & Conflict Reviewer Agent     │
  ├── 3. A2A Specialist Audit Service (:8001)      │
  └── 4. Conditional Routing                       │
         ├── AUTO_APPROVED                         │
         ├── PENDING_APPROVAL (Conflict / Missing) │
         └── Human Escalation                      │
        │                                          │
        ▼ (Webhook Trigger)                        │ (POST /api/enquiries/{id}/email-verified)
n8n Workflow Engine (:5678)                        │
  ├── Audit Logging                                │
  ├── Staff Escalation Email (SMTP)                │
  ├── Human Approval Webhook                       │
  ├── Approved Student Email Dispatch (SMTP)       │
  ├── 15s Delivery Wait                            │
  └── Python IMAP Receipt Verification ────────────┘

```

### Key Design Guarantees

* **Strict Provider Independence:** All LLM calls route centrally through `src/config/llm_factory.py` using Groq (`openai/gpt-oss-20b`), with zero hardcoded Gemini or OpenAI direct dependencies.

* **Policy Conflict & Missing-Evidence Detection:** Automatically detects when a newer circular (e.g., Fall 2026 Attendance Circular) supersedes an older policy (2025 Attendance Policy) or when an enquiry falls outside indexed campus documents, routing those tickets to `PENDING_APPROVAL`.

* **True IMAP Receipt Verification:** Instead of assuming email delivery succeeded when an SMTP node finishes, the workflow runs an active Python `imaplib` check against Gmail (`INBOX` / `[Gmail]/Sent Mail`) and updates `IMAP Verified: True` in SQLite and Streamlit.

## 2. Prerequisites

* **Operating System:** Windows 10 / Windows 11

* **Python:** Python `3.11` or `3.12` (64-bit)

* **Node.js & n8n:** Node.js `v18+` or `v20+` with `n8n` installed globally (`npm install -g n8n`)

* **Groq API Key:** Free or paid API key from [console.groq.com](https://console.groq.com) with access to `openai/gpt-oss-20b`

* **Gmail Account with App Password:**

  1. Enable **2-Step Verification** on your Google Account (`Google Account -> Security`).

  2. Create a 16-character **App Password** (`Google Account -> Security -> App passwords`).

## 3. Project Directory Structure

```
campus-helpdesk-assistant/
├── .env                          # Environment secrets & model configuration
├── .env.example                  # Template environment file
├── requirements.txt              # Pinned, conflict-free Python dependencies
├── verify_imap.py                # Standalone IMAP receipt verification script for n8n
├── data/
│   └── sample_docs/              # Indexed campus policy documents (.txt / .pdf)
│       ├── attendance_policy_2025.txt
│       ├── attendance_circular_fall_2026.txt
│       ├── exam_regulations_2025.txt
│       ├── fee_policy_2025.txt
│       └── library_rules_2025.txt
├── n8n/
│   └── campus_helpdesk_workflow.json
├── src/
│   ├── a2a_specialist/
│   │   ├── client.py             # Official A2A SDK client
│   │   └── server.py             # Standalone A2A specialist service (port 8001)
│   ├── agents/
│   │   └── helpdesk_crew.py      # CrewAI multi-agent definitions & sequential runner
│   ├── backend/
│   │   ├── database.py           # SQLite persistence & IMAP status tracking
│   │   └── main.py               # FastAPI REST API & webhook dispatcher (port 8000)
│   ├── config/
│   │   └── llm_factory.py        # Single source of truth for Groq LLM configuration
│   ├── frontend/
│   │   └── app.py                # Streamlit Student Portal & Staff Approval Queue (port 8501)
│   ├── graph/
│   │   └── workflow.py           # LangGraph state machine & conditional routing
│   └── rag/
│       └── vector_store.py       # ChromaDB + SentenceTransformer CPU RAG pipeline
└── tests/
    └── test_system.py            # Automated LLM, RAG, and live E2E system tests

```

## 4. Step 1: Virtual Environment & Dependency Setup (Windows 11)

Open **Windows Command Prompt (`cmd.exe`)** and navigate to the project root:

```
cd /d C:\Users\vijay\Documents\campus-helpdesk-assistant
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt

```

Verify that the core packages import cleanly:

```
python -c "import fastapi, streamlit, langgraph, crewai, chromadb, langchain_groq, a2a; print('All core packages imported successfully')"

```

## 5. Step 2: Environment Configuration (`.env`)

Create a `.env` file in the project root (`C:\Users\vijay\Documents\campus-helpdesk-assistant\.env`) with the following configuration:

```
# Primary LLM Configuration (Groq)
LLM_PROVIDER=groq
GROQ_API_KEY=gsk_your_actual_groq_api_key_here
GROQ_API_BASE=https://api.groq.com/openai/v1
GROQ_MODEL=openai/gpt-oss-20b

# Optional Role-Specific Overrides (Leave blank to inherit GROQ_MODEL)
GROQ_MODEL_ENQUIRY=
GROQ_MODEL_POLICY=
GROQ_MODEL_REVIEWER=
GROQ_MODEL_SPECIALIST=

# Service Ports & Endpoints
FASTAPI_HOST=127.0.0.1
FASTAPI_PORT=8000
A2A_BASE_URL=http://127.0.0.1:8001

# Storage & Embeddings
CHROMA_PERSIST_DIR=./chroma_db
DOCS_DIR=./data/sample_docs
EMBEDDING_MODEL=all-MiniLM-L6-v2
SQLITE_DB_PATH=./campus_helpdesk.db

# n8n Production Webhooks
N8N_WEBHOOK_URL=http://localhost:5678/webhook/campus-enquiry
N8N_APPROVAL_WEBHOOK_URL=http://localhost:5678/webhook/campus-approval

# SMTP & IMAP Credentials (Gmail App Password)
EMAIL_USER=your_helpdesk_email@gmail.com
EMAIL_APP_PASSWORD=your_16_char_gmail_app_password
STAFF_ESCALATION_EMAIL=admin_staff@gmail.com
SMTP_HOST=smtp.gmail.com
SMTP_PORT=465
IMAP_HOST=imap.gmail.com
IMAP_PORT=993

```

## 6. Step 3: Centralized Groq LLM Factory (`src/config/llm_factory.py`)

`src/config/llm_factory.py` serves as the single configuration point for both LangChain (`ChatGroq`) and CrewAI (`LiteLLM` via `groq/openai/gpt-oss-20b`):

* **`get_langchain_llm()`** strips any `groq/` prefix so `ChatGroq` sends `openai/gpt-oss-20b` directly to Groq's OpenAI-compatible API.

* **`get_crewai_llm()`** ensures the `groq/` provider prefix is present (`groq/openai/gpt-oss-20b`) so LiteLLM routes to Groq rather than OpenAI's endpoint.

Verify your Groq API key and model directly from Windows CMD:

```
python -c "from src.config.llm_factory import get_model_for_role, get_langchain_llm, get_crewai_llm; print('Active Model:', get_model_for_role('default')); print('LangChain Test:', get_langchain_llm('specialist').invoke('Reply with OK').content); c = get_crewai_llm('enquiry'); print('CrewAI Model:', c.model)"

```

## 7. Step 4: CPU-Based RAG Pipeline (`src/rag/vector_store.py`)

The RAG pipeline uses `all-MiniLM-L6-v2` on CPU with ChromaDB cosine similarity:

* **`min_similarity = 0.42`** and **`top_min_similarity = 0.45`** ensure that unrelated queries sharing generic campus vocabulary (such as *"What is the parking fee for electric scooters on campus?"*) are accurately flagged as `missing_evidence = True` instead of returning false-positive policy matches.

* When both a base policy (`is_circular: False`) and a superseding circular (`is_circular: True`) are retrieved across multiple sources, `potential_conflict` is set to `True` so LangGraph routes the ticket to human staff review.

## 8. Step 5: Starting the Core Services (A2A, FastAPI, Streamlit)

Open **three separate Windows CMD terminals**, activate `.venv` in each, and start the services in order:

### Terminal 1 — A2A Specialist Server (Port `8001`)

```
cd /d C:\Users\vijay\Documents\campus-helpdesk-assistant
.venv\Scripts\activate
set PYTHONPATH=.
python -m src.a2a_specialist.server

```

*Expected output:* `Uvicorn running on http://127.0.0.1:8001`

### Terminal 2 — FastAPI Backend Server (Port `8000`)

```
cd /d C:\Users\vijay\Documents\campus-helpdesk-assistant
.venv\Scripts\activate
set PYTHONPATH=.
python -m src.backend.main

```

*Expected output:* `Uvicorn running on http://127.0.0.1:8000`

### Terminal 3 — Streamlit Dashboard (Port `8501`)

```
cd /d C:\Users\vijay\Documents\campus-helpdesk-assistant
.venv\Scripts\activate
set PYTHONPATH=.
streamlit run src\frontend\app.py

```

*Expected output:* Opens **`http://localhost:8501`** in your browser. Verify in the left sidebar that:

* **Backend:** Online (`GROQ`)

* **Model:** `openai/gpt-oss-20b`

* **A2A Specialist:** Connected

## 9. Step 6: Running the Automated Pytest Verification Suite

With **Terminal 1 (A2A)** and **Terminal 2 (FastAPI)** running, open a **fourth CMD window** and run:

```
cd /d C:\Users\vijay\Documents\campus-helpdesk-assistant
.venv\Scripts\activate
python -m pytest tests/test_system.py -v

```

All three system tests should pass:

1. `test_llm_factory_no_gemini` — Confirms Groq-only configuration (`groq/openai/gpt-oss-20b`).

2. `test_rag_categories_and_conflicts` — Confirms policy retrieval, conflict detection, and missing-evidence rejection.

3. `test_a2a_and_fastapi_end_to_end` — Confirms live A2A specialist consultation, FastAPI `/api/enquiry`, and staff approval endpoints.

## 10. Step 7: Complete n8n Automation & IMAP Verification Setup

### 10.1 Create `verify_imap.py` in the Project Root

Create `C:\Users\vijay\Documents\campus-helpdesk-assistant\verify_imap.py` so n8n can run a clean, deterministic IMAP search without Windows `cmd.exe` quote-escaping issues:

```
import imaplib
import os
import sys
from dotenv import load_dotenv

load_dotenv()

ticket_id = sys.argv[1] if len(sys.argv) > 1 else ""
if not ticket_id:
    print("Missing ticket_id argument", file=sys.stderr)
    sys.exit(1)

user = os.getenv("EMAIL_USER", "").strip()
pwd = os.getenv("EMAIL_APP_PASSWORD", "").strip()
host = os.getenv("IMAP_HOST", "imap.gmail.com").strip()

mail = imaplib.IMAP4_SSL(host, 993)
mail.login(user, pwd)

# Check both INBOX and Gmail Sent Mail for the dispatched ticket ID
found = False
for mailbox in ["INBOX", '"[Gmail]/Sent Mail"']:
    status, _ = mail.select(mailbox)
    if status == "OK":
        _, data = mail.search(None, "SUBJECT", f"#{ticket_id}")
        if data and data[0]:
            print(f"VERIFIED in {mailbox}: msg_ids={data[0].decode()}")
            found = True
            break

mail.logout()
sys.exit(0 if found else 1)

```

### 10.2 Start n8n with Execute Command & Environment Variables Enabled

In n8n `v2.0+`, both `$env` access inside nodes and the **Execute Command** node are disabled by default. Start n8n from Windows CMD with those enabled:

```
set NODES_EXCLUDE=[]
set N8N_BLOCK_ENV_ACCESS_IN_NODE=false
set EMAIL_USER=your_helpdesk_email@gmail.com
set EMAIL_APP_PASSWORD=your_16_char_gmail_app_password
set STAFF_ESCALATION_EMAIL=admin_staff@gmail.com
n8n start

```

Open **`http://localhost:5678`** in your browser.

### 10.3 Import and Configure the Workflow

1. Click **Create Workflow** -> **`...` (top-right menu)** -> **Import from File** -> select `n8n/campus_helpdesk_workflow.json`.

2. **Configure SMTP Credentials:**

   * Double-click **Email - Notify Staff for Approval** -> **Credential to connect with** -> **Create New Credential (SMTP)**.

   * **Host:** `smtp.gmail.com` | **Port:** `465` | **SSL/TLS:** `Enabled` | **User:** your Gmail | **Password:** your 16-character App Password.

   * Select the same SMTP credential inside **Email - Send Approved Response**.

3. **Configure Delivery Wait Timer:**

   * Double-click **Wait - Allow Mail Delivery** and set **Wait Amount** to **`15` seconds** so Gmail finishes indexing the sent message before IMAP queries it.

4. **Replace the IMAP Trigger Node with Execute Command:**

   * Delete the built-in **IMAP - Verify Actual Receipt** trigger node (because `emailReadImap` is a passive trigger rather than an active mid-flow search action).

   * Click **`+`** after **Wait - Allow Mail Delivery**, add **Execute Command**, and connect its output to **HTTP - Confirm IMAP Verification in DB**.

   * Double-click **Execute Command**, switch **Command** to **Expression**, and enter:

     ```
     C:\Users\vijay\Documents\campus-helpdesk-assistant\.venv\Scripts\python.exe C:\Users\vijay\Documents\campus-helpdesk-assistant\verify_imap.py {{ $('Code - Normalize Approved Payload').item.json.id }}
     
     ```

5. **Configure the Final Database Verification Callback (`HTTP - Confirm IMAP Verification in DB`):**

   * Double-click **HTTP - Confirm IMAP Verification in DB**.

   * Set **Method** to `POST`.

   * Switch **URL** to **Expression** and paste the exact plain-text URL (ensure there are no Markdown `[...]` brackets around it):

     ```
     http://127.0.0.1:8000/api/enquiries/{{ $('Code - Normalize Approved Payload').item.json.id }}/email-verified
     
     ```

6. **Save and Activate:**

   * Click **Save** (`Ctrl + S`) in the top-right corner.

   * Toggle the **Inactive / Active** switch to **Active** (green).

## 11. Step 8: End-to-End Testing & Verification

### A. Automated Flow (Auto-Approved Library Query via n8n Webhook)

Run in Windows CMD (replace the email with your recipient email):

```
curl -X POST http://localhost:5678/webhook/campus-enquiry -H "Content-Type: application/json" -d "{\"enquiry\": \"How many books can an undergraduate student borrow?\", \"student_email\": \"your_helpdesk_email@gmail.com\"}"

```

* **Expected Result:**

  * FastAPI processes the enquiry as `Library` (`AUTO_APPROVED`).

  * n8n emails the student, waits 15 seconds, runs `verify_imap.py`, and calls `/email-verified`.

  * Streamlit (`http://localhost:8501`) displays `Status: AUTO_APPROVED | IMAP Verified: True`.

### B. Human-in-the-Loop Flow (Conflicting Attendance Circular via Streamlit)

1. Open **`http://localhost:8501`**.

2. In **Student Enquiry Portal**, submit:
   `What is the minimum attendance percentage required to sit for end-semester exams?`
   *(Keep **"Forward execution result to n8n automation webhook"** unchecked when submitting from Streamlit.)*

3. Observe `Category: Attendance`, the **Conflict Warning** banner, and `Approval Status: PENDING_APPROVAL`.

4. Switch to **Staff Review & Approval Queue**, review/edit the draft, and click **Approve & Dispatch Email**.

5. Wait \~18 seconds and click **Refresh Queue**.

* **Expected Result:** The ticket header updates to **`Status: APPROVED | IMAP Verified: True`** and the verified email appears in your inbox.

## 12. Troubleshooting Guide

| Symptom | Cause | Resolution | 
| ----- | ----- | ----- | 
| `NotFoundError: The model ... does not exist` | Stale model name in `.env` or `GROQ_MODEL_ENQUIRY` override | Set `GROQ_MODEL=openai/gpt-oss-20b` in `.env`, leave `GROQ_MODEL_*` overrides blank, and restart both port `8000` and `8001` servers. | 
| `Execute Command` missing in n8n node search | Disabled by default in n8n `v2.0+` | Restart n8n after running `set NODES_EXCLUDE=[]` in Windows CMD. | 
| `Invalid URL: [http://...](http://...)` in HTTP node | Rich-text Markdown link pasted into n8n expression editor | Clear the URL box (`Ctrl+A`, `Backspace`) and paste raw plain text (`Ctrl+Shift+V`) so the preview starts directly with `http://127.0.0.1:8000/...`. | 
| `IMAP Verified: False` despite receiving email | Wait timer too short or IMAP trigger node used instead of `verify_imap.py` | Ensure **Wait** is set to `15` seconds, **Execute Command** runs `verify_imap.py`, and the workflow is **Saved** and **Active**. | 
| `HTTP 404` on `/webhook/campus-enquiry` | Workflow is Inactive or URL uses `/webhook-test/` | Toggle the workflow to **Active** (green) in n8n and ensure `.env` uses `/webhook/...`. | 
