"""
app.py — SymptomAI
------------------
Modern conversational Streamlit interface wrapped around the user's existing
pre-trained `.pkl` symptom classification model (without retraining or modifying it).
"""

import html
from pathlib import Path
import time
import uuid
import streamlit as st

from model_utils import (
    find_model_path,
    inspect_model_schema,
    load_trained_model,
    predict_from_symptoms,
)
from symptom_extractor import (
    extract_duration,
    extract_symptoms,
    indicates_no_more_symptoms,
    suggest_related_symptoms,
)

APP_NAME = "SymptomAI"
APP_SUBTITLE = "AI-assisted symptom analysis"
DISCLAIMER_TEXT = (
    "This tool provides educational/model-based information and is not a medical "
    "diagnosis. For health concerns, consult a qualified healthcare professional."
)

EXAMPLE_PROMPTS = [
    "I've had a headache and fever since yesterday.",
    "I have a cough and feel very tired.",
    "I've been experiencing stomach pain.",
]


# ==============================================================================
# STYLING & SESSION STATE
# ==============================================================================
def load_css():
    """Load custom styles from styles.css."""
    css_path = Path(__file__).resolve().parent / "styles.css"
    if css_path.is_file():
        css = css_path.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def create_conversation():
    """Return a fresh conversation state object."""
    return {
        "id": str(uuid.uuid4())[:8],
        "title": "New conversation",
        "messages": [],
        "symptoms": [],
        "duration": None,
        "awaiting_duration": False,
        "awaiting_more_symptoms": False,
        "analyzed": False,
    }


def init_state():
    """Initialize conversation history and active conversation in session_state."""
    if "conversations" not in st.session_state:
        first = create_conversation()
        st.session_state.conversations = {first["id"]: first}
        st.session_state.conversation_order = [first["id"]]
        st.session_state.active_conv_id = first["id"]


def start_new_conversation():
    """Create and switch to a new blank conversation."""
    current = st.session_state.conversations.get(st.session_state.active_conv_id)
    if current and not current["messages"]:
        return

    new_conv = create_conversation()
    st.session_state.conversations[new_conv["id"]] = new_conv
    st.session_state.conversation_order.insert(0, new_conv["id"])
    st.session_state.active_conv_id = new_conv["id"]


def get_active_conversation():
    """Return the active conversation dict."""
    return st.session_state.conversations[st.session_state.active_conv_id]


# ==============================================================================
# CONVERSATION ENGINE
# ==============================================================================
def format_symptom_list(symptom_keys, display_map):
    """Format a list of symptom keys as readable bold text: **Headache** and **Fever**."""
    names = [f"**{display_map.get(k, k)}**" for k in symptom_keys]
    if len(names) == 1:
        return names[0]
    if len(names) == 2:
        return f"{names[0]} and {names[1]}"
    return ", ".join(names[:-1]) + f", and {names[-1]}"


def process_user_message(conv, user_text, model, schema):
    """
    Extract symptoms and duration from `user_text`, decide whether to ask a
    follow-up question or run the ML model, and return the assistant message dict.
    """
    if conv["title"] == "New conversation":
        snippet = user_text.strip()
        conv["title"] = (snippet[:32] + "...") if len(snippet) > 32 else snippet

    newly_found = extract_symptoms(user_text, schema["symptom_keys"])
    duration_found = extract_duration(user_text)

    if duration_found:
        conv["duration"] = duration_found
    elif conv["awaiting_duration"] and not newly_found and not indicates_no_more_symptoms(user_text):
        # Record brief natural duration answers like "two days" or "since morning"
        cleaned_reply = user_text.strip().rstrip(".")
        if 1 <= len(cleaned_reply.split()) <= 6:
            conv["duration"] = cleaned_reply

    added_new_symptom = False
    for sym in newly_found:
        if sym not in conv["symptoms"]:
            conv["symptoms"].append(sym)
            added_new_symptom = True

    display_map = schema["display_map"]
    total_symptoms = len(conv["symptoms"])
    no_more = indicates_no_more_symptoms(user_text)

    # 1. No symptoms identified yet
    if total_symptoms == 0:
        return {
            "role": "assistant",
            "content": (
                "I didn't recognize specific symptoms in your message yet. "
                "Could you describe what you're feeling—for example, headache, "
                "fever, cough, fatigue, or stomach pain?"
            ),
            "symptoms_snapshot": None,
            "duration_snapshot": None,
            "analysis": None,
        }

    # 2. Only 1 symptom so far and we haven't asked for additional context yet
    if total_symptoms == 1 and not no_more and not conv["awaiting_more_symptoms"]:
        sym_label = format_symptom_list(conv["symptoms"], display_map)
        suggestions = ", ".join(suggest_related_symptoms(conv["symptoms"]))

        if conv["duration"] is None:
            conv["awaiting_duration"] = True
            conv["awaiting_more_symptoms"] = True
            reply = (
                f"I identified {sym_label}. How long have you been experiencing this, "
                f"and do you have any other symptoms (such as {suggestions})?"
            )
        else:
            conv["awaiting_duration"] = False
            conv["awaiting_more_symptoms"] = True
            reply = (
                f"Thanks, I've recorded {sym_label} ({conv['duration']}). "
                f"Are you experiencing any other symptoms (such as {suggestions}), "
                "or is that everything?"
            )

        return {
            "role": "assistant",
            "content": reply,
            "symptoms_snapshot": [display_map[s] for s in conv["symptoms"]],
            "duration_snapshot": conv["duration"],
            "analysis": None,
        }

    # 3. Multiple symptoms collected, but duration hasn't been asked yet
    if total_symptoms >= 2 and conv["duration"] is None and not conv["awaiting_duration"]:
        conv["awaiting_duration"] = True
        sym_list_text = format_symptom_list(conv["symptoms"], display_map)
        return {
            "role": "assistant",
            "content": (
                f"I identified {sym_list_text}. How long have you had these symptoms?"
            ),
            "symptoms_snapshot": [display_map[s] for s in conv["symptoms"]],
            "duration_snapshot": None,
            "analysis": None,
        }

    # 4. Enough information collected -> run the pre-trained .pkl model
    was_follow_up = conv["awaiting_duration"] or conv["awaiting_more_symptoms"]
    conv["awaiting_duration"] = False
    conv["awaiting_more_symptoms"] = False

    # If user previously ran an analysis and just asked a general question without new symptoms
    if conv["analyzed"] and not added_new_symptom and not duration_found and not no_more:
        return {
            "role": "assistant",
            "content": (
                "If you'd like to update the analysis, let me know any additional "
                "symptoms you're experiencing, or start a **New conversation** from the sidebar."
            ),
            "symptoms_snapshot": None,
            "duration_snapshot": None,
            "analysis": None,
        }

    analysis = predict_from_symptoms(model, schema, conv["symptoms"], top_k=3)
    conv["analyzed"] = True

    ack_prefix = "Thanks. I've recorded that. " if was_follow_up else ""
    top_pred = analysis["top_prediction"]
    top_conf = analysis["top_confidence"]

    if top_conf is not None:
        summary = (
            f"{ack_prefix}I've analyzed the symptoms you provided. "
            f"The model's highest-ranked result is **{top_pred}**, "
            f"with a model confidence of **{top_conf:.0f}%**."
        )
    else:
        summary = (
            f"{ack_prefix}I've analyzed the symptoms you provided. "
            f"The model's output category is **{top_pred}**."
        )

    return {
        "role": "assistant",
        "content": summary,
        "symptoms_snapshot": [display_map[s] for s in conv["symptoms"]],
        "duration_snapshot": conv["duration"],
        "analysis": analysis,
    }


# ==============================================================================
# HTML RENDERING HELPERS
# ==============================================================================
def _clean_html(snippet):
    """Strip line-leading indentation and blank lines so Markdown never treats HTML as code."""
    return "".join(line.strip() for line in snippet.splitlines() if line.strip())


def render_symptoms_identified_box(symptom_labels, duration_label=None):
    """Render a compact 'Symptoms identified' card when awaiting follow-up."""
    pills_html = "".join(
        f'<span class="symptom-pill">✓ {html.escape(label)}</span>'
        for label in symptom_labels
    )
    if duration_label:
        pills_html += (
            f'<span class="duration-pill">Duration: {html.escape(duration_label)}</span>'
        )

    card_html = _clean_html(
        f"""
        <div class="symptoms-box">
            <div class="section-kicker">Symptoms identified</div>
            <div class="symptom-pills">{pills_html}</div>
        </div>
        """
    )
    st.markdown(card_html, unsafe_allow_html=True)


def render_analysis_card(symptom_labels, duration_label, analysis):
    """Render the structured SYMPTOMS IDENTIFIED + MODEL RESULTS card."""
    pills_html = "".join(
        f'<span class="symptom-pill">✓ {html.escape(label)}</span>'
        for label in symptom_labels
    )
    if duration_label:
        pills_html += (
            f'<span class="duration-pill">Duration: {html.escape(duration_label)}</span>'
        )

    rows_parts = []
    for idx, (cls_name, pct) in enumerate(analysis["ranked_results"]):
        safe_cls = html.escape(cls_name)
        if pct is not None:
            fill_cls = "progress-fill" if idx == 0 else "progress-fill progress-fill-secondary"
            width_val = max(0.0, min(100.0, float(pct)))
            rows_parts.append(
                f'<div class="result-row">'
                f'<div class="result-row-header">'
                f'<span class="result-class-name">{safe_cls}</span>'
                f'<span class="result-pct">{pct:.0f}%</span>'
                f'</div>'
                f'<div class="progress-track">'
                f'<div class="{fill_cls}" style="width: {width_val}%;"></div>'
                f'</div>'
                f'</div>'
            )
        else:
            rows_parts.append(
                f'<div class="result-row">'
                f'<div class="result-row-header">'
                f'<span class="result-class-name">{safe_cls}</span>'
                f'<span class="result-pct">Model output</span>'
                f'</div>'
                f'</div>'
            )

    rows_html = "".join(rows_parts)
    card_html = _clean_html(
        f"""
        <div class="analysis-card">
            <div class="section-kicker">Symptoms identified</div>
            <div class="symptom-pills">{pills_html}</div>
            <div class="analysis-divider"></div>
            <div class="section-kicker">Model results</div>
            <div class="match-subtitle">
                <span>Possible match</span>
                <span class="match-note">Model confidence (not a medical diagnosis)</span>
            </div>
            {rows_html}
            <div class="card-disclaimer">{html.escape(DISCLAIMER_TEXT)}</div>
        </div>
        """
    )
    st.markdown(card_html, unsafe_allow_html=True)


# ==============================================================================
# SIDEBAR & LANDING UI
# ==============================================================================
def render_sidebar(schema):
    """Render the clean SaaS sidebar with navigation, history, info, and disclaimer."""
    with st.sidebar:
        st.markdown(f'<div class="sidebar-brand">✦ {APP_NAME}</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="sidebar-sub">{APP_SUBTITLE}</div>', unsafe_allow_html=True)

        if schema is not None:
            num_diseases = len(schema["classes"])
            num_symptoms = len(schema["symptom_keys"])
            st.markdown(
                _clean_html(
                    f"""
                    <div class="sidebar-stats">
                        <div class="sidebar-stat-card">
                            <div class="sidebar-stat-num">{num_diseases}</div>
                            <div class="sidebar-stat-label">Diseases trained</div>
                        </div>
                        <div class="sidebar-stat-card">
                            <div class="sidebar-stat-num">{num_symptoms}</div>
                            <div class="sidebar-stat-label">Tracked symptoms</div>
                        </div>
                    </div>
                    """
                ),
                unsafe_allow_html=True,
            )

        st.divider()

        if st.button("＋ New conversation", use_container_width=True):
            start_new_conversation()
            st.rerun()

        st.markdown("**Conversation history**")
        for conv_id in st.session_state.conversation_order:
            conv = st.session_state.conversations[conv_id]
            is_active = conv_id == st.session_state.active_conv_id
            prefix = "● " if is_active else "○ "
            if st.button(
                f"{prefix}{conv['title']}",
                key=f"hist_{conv_id}",
                use_container_width=True,
            ):
                st.session_state.active_conv_id = conv_id
                st.rerun()

        st.divider()
        with st.expander("About", expanded=False):
            st.write(
                f"**{APP_NAME}** pairs natural-language symptom extraction with a "
                "pre-trained Scikit-learn classification model."
            )
            if schema is not None:
                st.caption(
                    f"Model: `{schema['model_type']}` · "
                    f"Symptoms: `{len(schema['symptom_keys'])}` · "
                    f"Diseases: `{len(schema['classes'])}`"
                )

        with st.expander("How it works", expanded=False):
            st.markdown(
                "1. Describe your symptoms in plain English.\n"
                "2. Standardized symptoms are extracted and shown back to you.\n"
                "3. Follow-up questions gather missing context (such as duration).\n"
                "4. Your existing `.pkl` model scores the symptoms and displays model confidence."
            )

        st.markdown("**Disclaimer**")
        st.markdown(
            f'<div class="sidebar-disclaimer">{html.escape(DISCLAIMER_TEXT)}</div>',
            unsafe_allow_html=True,
        )


def render_landing_screen(schema):
    """Render the welcome hero, dataset coverage stats, and clickable example cards."""
    num_diseases = len(schema["classes"])
    num_symptoms = len(schema["symptom_keys"])
    model_name = html.escape(schema["model_type"])

    hero_html = _clean_html(
        f"""
        <div class="landing-hero">
            <div class="brand-pill">✦ {APP_NAME} &middot; {APP_SUBTITLE}</div>
            <h1 class="landing-title">Tell me what you're experiencing.</h1>
            <p class="landing-subtitle">
                Describe your symptoms naturally in plain English. I will identify
                key symptoms, ask quick follow-ups if needed, and share model-based results.
            </p>
            <div class="stats-strip">
                <span class="stat-chip"><strong>{num_diseases}</strong> diseases</span>
                <span class="stat-chip"><strong>{num_symptoms}</strong> symptoms</span>
                <span class="stat-chip">Model: <strong>{model_name}</strong></span>
            </div>
        </div>
        <div class="examples-heading">Try an example</div>
        """
    )
    st.markdown(hero_html, unsafe_allow_html=True)

    cols = st.columns(len(EXAMPLE_PROMPTS))
    selected_example = None
    for idx, prompt_text in enumerate(EXAMPLE_PROMPTS):
        with cols[idx]:
            if st.button(prompt_text, key=f"ex_{idx}", use_container_width=True):
                selected_example = prompt_text

    return selected_example


def render_chat_history(conv):
    """Render all stored messages in the active conversation."""
    for msg in conv["messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("analysis"):
                render_analysis_card(
                    msg["symptoms_snapshot"],
                    msg.get("duration_snapshot"),
                    msg["analysis"],
                )
            elif msg.get("symptoms_snapshot"):
                render_symptoms_identified_box(
                    msg["symptoms_snapshot"],
                    msg.get("duration_snapshot"),
                )


def handle_new_input(conv, user_text, model, schema):
    """Append user turn, display typing indicator, run assistant response, and save."""
    conv["messages"].append({"role": "user", "content": user_text})
    with st.chat_message("user"):
        st.markdown(user_text)

    with st.chat_message("assistant"):
        with st.spinner("Analyzing your symptoms..."):
            time.sleep(0.25)
            assistant_msg = process_user_message(conv, user_text, model, schema)

        st.markdown(assistant_msg["content"])
        if assistant_msg.get("analysis"):
            render_analysis_card(
                assistant_msg["symptoms_snapshot"],
                assistant_msg.get("duration_snapshot"),
                assistant_msg["analysis"],
            )
        elif assistant_msg.get("symptoms_snapshot"):
            render_symptoms_identified_box(
                assistant_msg["symptoms_snapshot"],
                assistant_msg.get("duration_snapshot"),
            )

    conv["messages"].append(assistant_msg)


# ==============================================================================
# MAIN ENTRYPOINT
# ==============================================================================
def main():
    st.set_page_config(
        page_title=f"{APP_NAME} — {APP_SUBTITLE}",
        page_icon="✦",
        layout="centered",
    )

    load_css()
    init_state()

    model_path, expected_path = find_model_path()
    if model_path is None:
        render_sidebar(schema=None)
        st.error(
            f"Pre-trained model file **`symptom_model.pkl`** was not found.\n\n"
            f"Please place your existing `symptom_model.pkl` file at:\n\n`{expected_path}`"
        )
        st.stop()

    try:
        model = load_trained_model(str(model_path))
        schema = inspect_model_schema(model)
    except Exception as exc:
        render_sidebar(schema=None)
        st.error(
            "Unable to load `symptom_model.pkl`. Please verify the file is intact "
            f"and compatible with your installed scikit-learn version.\n\nDetails: `{exc}`"
        )
        st.stop()

    render_sidebar(schema)
    active_conv = get_active_conversation()

    clicked_example = None
    if not active_conv["messages"]:
       clicked_example = render_landing_screen(schema)
    else:
        st.markdown(
            f"""
            <div class="compact-header">
                <div>
                    <span class="compact-brand">✦ {APP_NAME}</span>
                    <span class="compact-sub">{APP_SUBTITLE}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        render_chat_history(active_conv)

    user_input = st.chat_input("Describe what you're experiencing...")
    prompt_to_process = clicked_example or user_input

    if prompt_to_process:
        handle_new_input(active_conv, prompt_to_process, model, schema)
        if clicked_example:
            st.rerun()


if __name__ == "__main__":
    main()
