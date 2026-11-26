import streamlit as st
import json
import re
import requests
from io import BytesIO
from docx import Document

st.set_page_config(page_title="AI Meeting Minutes Generator", page_icon="📝", layout="wide")

# ---------------- PROMPT ENGINEERING ----------------
SYSTEM_PROMPT = """
You are a precise meeting-minutes assistant. Use only information explicitly present
in the transcript. Never invent attendees, decisions, owners, dates, or deadlines.
If information is missing, use null or an empty list. Return valid JSON when asked.
"""

ROLE_PROMPT = """
Act as an experienced corporate secretary. Identify the meeting purpose, key
discussion points, decisions, action items, owners, and deadlines. Be concise,
neutral, and faithful to the transcript.
"""

FEW_SHOT_EXAMPLE = """
Example:
Transcript: "Riya: I will send the revised budget by Friday. Aman: We approve the
marketing plan. The team will meet again next Monday."
Expected action item: {"task":"Send the revised budget","owner":"Riya","deadline":"Friday"}
Expected decision: "The marketing plan was approved."
"""

SAMPLE_TRANSCRIPTS = {
    "Project Planning Meeting (Default)": """Meeting: Project Planning Meeting
Date: 26 November 2026

Aman: We need to finalize the college event website this week.
Riya: I will prepare the homepage design by Friday.
Aman: The team approved the proposed website layout.
Karan: I will complete the registration module by Monday.
Riya: We discussed the event schedule and participant registration process.
Aman: Karan will test the registration module before the next review.
The team agreed to review progress next Wednesday.""",

    "Client Budget & Launch Review": """Meeting: Q4 Product Launch & Budget Review
Date: 28 November 2026

Sneha: Let's review the marketing budget for the December launch.
Vikram: I will finalize the ad spend sheet by Thursday.
Sneha: The team decided to allocate 40% of the budget to social media campaigns.
Arjun: I will coordinate with the design vendor by next Tuesday.
Sneha: We approved the final launch date of 15 December 2026.
The team will meet again next Friday to review vendor quotes."""
}

def ollama_generate(prompt, model):
    response = requests.post(
        "http://localhost:11434/api/generate",
        json={"model": model, "prompt": prompt, "stream": False},
        timeout=180
    )
    response.raise_for_status()
    return response.json().get("response", "")

def extract_json(text):
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        raise ValueError("No JSON object found in model response.")
    return json.loads(match.group(0))

def build_followup_email(data):
    title = data.get("meeting_title") or "Recent Meeting"
    date = data.get("meeting_date") or "today"
    attendees = ", ".join(data.get("attendees") or ["Team"])
    decisions = "\n".join(f"- {d}" for d in (data.get("decisions") or ["None recorded"]))
    actions = "\n".join(
        f"- {a.get('task')} (Owner: {a.get('owner') or 'TBD'} | Deadline: {a.get('deadline') or 'TBD'})"
        for a in (data.get("action_items") or [])
    ) or "- No action items assigned"
    next_mtg = data.get("next_meeting") or "To be announced"

    return f"""Subject: Minutes & Action Items — {title} ({date})

Hi {attendees},

Thank you for attending {title}. Here is a quick recap of our key decisions and assigned responsibilities:

KEY DECISIONS:
{decisions}

ACTION ITEMS:
{actions}

NEXT MEETING:
{next_mtg}

Best regards,
Corporate Secretary / Meeting Assistant"""

def ai_pipeline(transcript, model):
    # Stage 1: Summarization
    summary_prompt = f"""{SYSTEM_PROMPT}
{ROLE_PROMPT}
TASK: Summarize the meeting in 4-7 concise Markdown bullet points starting with '- '.
{FEW_SHOT_EXAMPLE}
TRANSCRIPT:
{transcript}
SUMMARY:
"""
    summary = ollama_generate(summary_prompt, model)

    # Stage 2: Structured JSON Extraction
    extraction_prompt = f"""{SYSTEM_PROMPT}
{ROLE_PROMPT}
TASK: Extract decisions and action items from the transcript.
Return ONLY valid JSON with exactly this schema:
{{
  "meeting_title": "string or null",
  "meeting_date": "string or null",
  "attendees": ["name"],
  "discussion_points": ["point"],
  "decisions": ["decision"],
  "action_items": [
    {{"task":"string","owner":"string or null","deadline":"string or null"}}
  ],
  "next_meeting": "string or null"
}}
{FEW_SHOT_EXAMPLE}
TRANSCRIPT:
{transcript}
JSON:
"""
    raw_json_response = ollama_generate(extraction_prompt, model)
    extracted = extract_json(raw_json_response)
    extracted["summary"] = summary
    extracted["_chain_trace"] = {
        "stage_1_summary_output": summary,
        "stage_2_raw_json_output": raw_json_response
    }
    return extracted

# ---------------- OFFLINE FALLBACK ----------------
def fallback_pipeline(transcript):
    lines = [x.strip() for x in transcript.splitlines() if x.strip()]
    title = "Meeting Minutes"
    meeting_date = None
    attendees = []
    content_lines = []

    for line in lines:
        if re.match(r"Meeting\s*:", line, re.I):
            title = line.split(":", 1)[1].strip()
        elif re.match(r"Date\s*:", line, re.I):
            meeting_date = line.split(":", 1)[1].strip()
        else:
            content_lines.append(line)

    clean_sentences = []
    for line in content_lines:
        match = re.match(r"^([A-Z][a-z]+)\s*:\s*(.*)", line)
        if match:
            speaker = match.group(1)
            sentence = match.group(2).strip()
            if speaker not in attendees:
                attendees.append(speaker)
        else:
            speaker = None
            sentence = line.strip()
        if sentence:
            clean_sentences.append((speaker, sentence))

    sentences = [s for _, s in clean_sentences if len(s) > 10]
    keywords = [
        "decided", "approved", "agree", "deadline", "action",
        "will", "responsible", "complete", "submit", "send",
        "prepare", "review", "discuss", "budget"
    ]
    ranked = sorted(
        sentences,
        key=lambda s: sum(kw in s.lower() for kw in keywords),
        reverse=True
    )
    summary = "\n".join("- " + s for s in ranked[:6])

    decisions = [
        s for s in sentences
        if re.search(r"\b(decided|approved|finalized)\b", s, re.I)
        and not re.search(r"\b(next meeting|meet again|review progress)\b", s, re.I)
    ]

    actions = []
    for speaker, sentence in clean_sentences:
        if not re.search(r"\b(will|must|responsible|should)\b", sentence, re.I):
            continue
        owner = None
        task = sentence

        named_owner = re.match(r"^([A-Z][a-z]+)\s+will\s+(.*)", sentence)
        if named_owner:
            owner = named_owner.group(1)
            task = named_owner.group(2)
        elif re.match(r"^I\s+will\s+", sentence, re.I):
            owner = speaker
            task = re.sub(r"^I\s+will\s+", "", sentence, flags=re.I)

        deadline_match = re.search(r"\bby\s+([^,.!?]+)", sentence, re.I)
        deadline = deadline_match.group(0) if deadline_match else None
        if deadline:
            task = re.sub(r"\s+by\s+[^,.!?]+", "", task, flags=re.I)

        actions.append({
            "task": task.strip(),
            "owner": owner,
            "deadline": deadline
        })

    next_meeting = None
    for sentence in sentences:
        if re.search(r"\b(next meeting|meet again|review progress|will meet again)\b", sentence, re.I):
            next_meeting = sentence
            break

    return {
        "meeting_title": title,
        "meeting_date": meeting_date,
        "attendees": attendees,
        "summary": summary,
        "discussion_points": sentences[:10],
        "decisions": decisions[:10],
        "action_items": actions,
        "next_meeting": next_meeting,
        "_chain_trace": {
            "stage_1_summary_output": summary,
            "stage_2_raw_json_output": "Generated via rule-based offline NLP fallback."
        }
    }

def normalize(data):
    defaults = {
        "meeting_title": "Meeting Minutes", "meeting_date": None, "attendees": [],
        "summary": "", "discussion_points": [], "decisions": [],
        "action_items": [], "next_meeting": None
    }
    for key, value in defaults.items():
        data.setdefault(key, value)
    data["followup_email"] = build_followup_email(data)
    return data

def make_docx(data):
    doc = Document()
    doc.add_heading("Minutes of Meeting (MoM)", 0)

    meta_table = doc.add_table(rows=3, cols=2)
    meta_table.style = "Light Grid Accent 1"
    meta_rows = [
        ("Meeting Title", str(data.get("meeting_title") or "Not specified")),
        ("Date", str(data.get("meeting_date") or "Not specified")),
        ("Attendees", ", ".join(data.get("attendees") or []) or "Not identified"),
    ]
    for row, (label, val) in zip(meta_table.rows, meta_rows):
        row.cells[0].text = label
        row.cells[1].text = val

    doc.add_heading("1. Executive Summary", level=1)
    doc.add_paragraph(data.get("summary") or "Not available")

    doc.add_heading("2. Key Discussion Points", level=1)
    for item in data.get("discussion_points") or ["Not identified"]:
        doc.add_paragraph(str(item), style="List Bullet")

    doc.add_heading("3. Key Decisions", level=1)
    for item in data.get("decisions") or ["No explicit decisions identified"]:
        doc.add_paragraph(str(item), style="List Bullet")

    doc.add_heading("4. Action Items & Responsibilities", level=1)
    table = doc.add_table(rows=1, cols=3)
    table.style = "Light List Accent 1"
    for cell, text in zip(table.rows[0].cells, ["Task", "Owner", "Deadline"]):
        cell.text = text
    for item in data.get("action_items") or []:
        cells = table.add_row().cells
        cells[0].text = str(item.get("task") or "")
        cells[1].text = str(item.get("owner") or "Not specified")
        cells[2].text = str(item.get("deadline") or "Not specified")
    if not data.get("action_items"):
        table.add_row().cells[0].text = "No action items identified"

    doc.add_heading("5. Next Meeting", level=1)
    doc.add_paragraph(str(data.get("next_meeting") or "Not specified"))

    doc.add_paragraph("\nPrepared by: AI Meeting Minutes Assistant  |  Status: Draft for Review")
    bio = BytesIO()
    doc.save(bio)
    bio.seek(0)
    return bio

# ---------------- USER INTERFACE ----------------
st.title("📝 AI-Powered Meeting Minutes Generator")
st.caption("Transform raw meeting transcripts into structured minutes, decisions, action items, and follow-up emails.")

with st.sidebar:
    st.header("⚙️ Processing Settings")
    mode = st.radio("Processing mode", ["Automatic (AI if available)", "Local NLP fallback"])
    model = st.text_input("Ollama model", value="llama3.2:3b",
                          help="Install this model in Ollama before selecting AI mode.")
    st.info("AI mode uses local Ollama at http://localhost:11434. Falls back automatically if offline.")

    with st.expander("🔍 View Prompt Engineering Setup"):
        st.markdown("**System Prompt**")
        st.code(SYSTEM_PROMPT.strip(), language="text")
        st.markdown("**Role Prompt**")
        st.code(ROLE_PROMPT.strip(), language="text")
        st.markdown("**Few-Shot Example**")
        st.code(FEW_SHOT_EXAMPLE.strip(), language="text")

col_up, col_preset = st.columns([1, 1])
with col_up:
    uploaded = st.file_uploader("Upload a meeting transcript (.txt)", type=["txt"])
with col_preset:
    preset_choice = st.selectbox("Or choose a sample transcript", list(SAMPLE_TRANSCRIPTS.keys()))

transcript = st.text_area("Meeting Transcript", value=SAMPLE_TRANSCRIPTS[preset_choice], height=220)
if uploaded is not None:
    transcript = uploaded.getvalue().decode("utf-8", errors="replace")
    st.text_area("Uploaded transcript preview", value=transcript, height=150, disabled=True)

if st.button("✨ Generate Meeting Minutes", type="primary", use_container_width=True):
    if not transcript.strip():
        st.error("Please upload or paste a meeting transcript.")
    else:
        with st.status("Running Meeting Minutes Pipeline...", expanded=True) as status:
            data = None
            used_mode = "Local NLP fallback"
            if mode != "Local NLP fallback":
                try:
                    st.write("Stage 1 & 2: Running Prompt Chain on local Ollama LLM...")
                    data = ai_pipeline(transcript, model.strip())
                    used_mode = f"Local AI ({model})"
                except Exception as exc:
                    st.warning(f"Local AI unavailable; switched to NLP fallback. ({exc})")
            if data is None:
                st.write("Extracting entities, decisions, and action items via NLP rules...")
                data = fallback_pipeline(transcript)
            st.write("Stage 3: Formatting structured JSON, Word report & follow-up email...")
            data = normalize(data)
            st.session_state["mom_data"] = data
            st.session_state["used_mode"] = used_mode
            status.update(label=f"Minutes generated using: {used_mode}", state="complete", expanded=False)

if "mom_data" in st.session_state:
    data = st.session_state["mom_data"]
    chain_trace = data.pop("_chain_trace", None)

    st.divider()
    st.subheader(f"📋 {data.get('meeting_title') or 'Meeting Minutes'}")
    st.caption(f"📅 Date: **{data.get('meeting_date') or 'Not specified'}**  |  👥 Attendees: **{', '.join(data.get('attendees') or ['Not identified'])}**")

    # KPI Metrics Row
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Attendees", len(data.get("attendees") or []))
    m2.metric("Decisions", len(data.get("decisions") or []))
    m3.metric("Action Items", len(data.get("action_items") or []))
    missing_deadlines = sum(1 for a in (data.get("action_items") or []) if not a.get("deadline"))
    m4.metric("Missing Deadlines", missing_deadlines)

    if missing_deadlines > 0:
        st.warning(f"⚠️ Human-in-the-loop check: {missing_deadlines} action item(s) have no explicit deadline.")

    # Organized Tabs
    tab1, tab2, tab3, tab4 = st.tabs([
        "📄 Executive Minutes",
        "✉️ Follow-Up Email",
        "🧩 Structured JSON",
        "🔗 Prompt Chain Trace"
    ])

    with tab1:
        st.markdown("### Meeting Summary")
        st.markdown(data.get("summary") or "Not available")

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("### ✅ Decisions")
            for item in data.get("decisions") or ["No explicit decisions identified"]:
                st.write("• " + str(item))
        with c2:
            st.markdown("### 💬 Discussion Points")
            for item in data.get("discussion_points") or ["Not identified"]:
                st.write("• " + str(item))

        st.markdown("### 📌 Action Items & Responsibilities")
        st.dataframe(
            data.get("action_items") or [{"task": "No action items identified", "owner": "—", "deadline": "—"}],
            use_container_width=True
        )
        st.info(f"**Next Meeting:** {data.get('next_meeting') or 'Not specified'}")

    with tab2:
        st.markdown("### Ready-to-Send Follow-Up Email")
        st.code(data.get("followup_email", ""), language="text")

    with tab3:
        st.markdown("### Validated JSON Schema Output")
        st.json(data)

    with tab4:
        st.markdown("### Multi-Stage Prompt Chaining Output")
        if chain_trace:
            st.markdown("**Stage 1 Output (Summarization Prompt):**")
            st.info(chain_trace.get("stage_1_summary_output", ""))
            st.markdown("**Stage 2 Output (JSON Extraction Prompt):**")
            st.code(chain_trace.get("stage_2_raw_json_output", ""), language="json")

    if chain_trace:
        data["_chain_trace"] = chain_trace

    st.divider()
    d1, d2 = st.columns(2)
    with d1:
        st.download_button(
            "⬇ Download Official MoM Report (.docx)",
            data=make_docx(data),
            file_name="Meeting_Minutes_Report.docx",
            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            use_container_width=True
        )
    with d2:
        clean_export = {k: v for k, v in data.items() if not k.startswith("_")}
        st.download_button(
            "⬇ Download Structured JSON (.json)",
            data=json.dumps(clean_export, indent=2),
            file_name="meeting_minutes.json",
            mime="application/json",
            use_container_width=True
        )