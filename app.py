"""
app.py — Streamlit UI for the Multi-Stage RAG Failover Agent.

Features:
  • Sidebar: document uploader with live re-ingestion
  • Chat interface with stage badge + source panel
  • Colour-coded stage indicator (green → yellow → blue → orange → red)
  • Agent is cached in session state (no reload on each interaction)
"""

import os
import tempfile
import streamlit as st

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="RAG Failover Agent",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

/* Global */
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* Dark background */
.stApp { background: #0f1117; color: #e0e0e0; }

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #1a1f2e 0%, #0f1117 100%);
    border-right: 1px solid rgba(255,255,255,0.08);
}

/* Header banner */
.hero-banner {
    background: linear-gradient(135deg, #1e3a5f 0%, #0d2137 50%, #1a1030 100%);
    border: 1px solid rgba(100, 180, 255, 0.2);
    border-radius: 16px;
    padding: 28px 32px;
    margin-bottom: 24px;
    box-shadow: 0 4px 32px rgba(0, 120, 255, 0.15);
}
.hero-title {
    font-size: 2rem; font-weight: 700;
    background: linear-gradient(90deg, #60c0ff, #a78bfa);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    margin-bottom: 6px;
}
.hero-sub { color: #8899aa; font-size: 0.95rem; }

/* Stage badge */
.stage-badge {
    display: inline-block;
    padding: 6px 16px;
    border-radius: 20px;
    font-size: 0.85rem;
    font-weight: 600;
    margin-bottom: 16px;
}
.badge-1 { background: rgba(0,200,100,0.15); color: #00c864; border: 1px solid rgba(0,200,100,0.3); }
.badge-2 { background: rgba(255,200,0,0.12); color: #ffcc00; border: 1px solid rgba(255,200,0,0.3); }
.badge-3 { background: rgba(80,140,255,0.15); color: #60aaff; border: 1px solid rgba(80,140,255,0.3); }
.badge-4 { background: rgba(255,140,0,0.12); color: #ff8c00; border: 1px solid rgba(255,140,0,0.3); }
.badge-5 { background: rgba(255,60,60,0.12);  color: #ff4040; border: 1px solid rgba(255,60,60,0.3); }

/* Chat messages */
.user-msg {
    background: rgba(80,140,255,0.1);
    border-left: 3px solid #60aaff;
    border-radius: 0 12px 12px 0;
    padding: 14px 18px;
    margin-bottom: 12px;
}
.bot-msg {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 12px;
    padding: 18px 22px;
    margin-bottom: 20px;
}

/* Source chunk card */
.chunk-card {
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 10px;
    padding: 12px 16px;
    margin-bottom: 10px;
    font-size: 0.82rem;
    line-height: 1.55;
    color: #b0b8c8;
}
.chunk-header {
    font-size: 0.75rem;
    color: #60aaff;
    font-weight: 600;
    margin-bottom: 6px;
}

/* Pipeline diagram */
.pipeline-step {
    display: flex; align-items: center;
    gap: 10px; margin: 6px 0;
    font-size: 0.82rem; color: #8899aa;
}
.step-num {
    width: 22px; height: 22px; border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    font-size: 0.72rem; font-weight: 700; flex-shrink: 0;
}
.step-active { background: #60aaff; color: #0f1117; }
.step-done   { background: #00c864; color: #0f1117; }
.step-idle   { background: rgba(255,255,255,0.1); color: #8899aa; }

/* Input */
textarea { background: #1a2035 !important; border-color: rgba(100,180,255,0.25) !important; }

/* Scrollable source panel */
.source-panel { max-height: 420px; overflow-y: auto; padding-right: 4px; }
</style>
""", unsafe_allow_html=True)


# ── Session state helpers ─────────────────────────────────────────────────────

def _init_state():
    if "agent" not in st.session_state:
        st.session_state.agent = None
    if "history" not in st.session_state:
        st.session_state.history = []   # list of RAGResult.to_dict()
    if "index_loaded" not in st.session_state:
        st.session_state.index_loaded = False


def _get_agent():
    """Lazy-load agent (cached in session state)."""
    if st.session_state.agent is None:
        with st.spinner("🔧 Loading embedding model…"):
            from rag_agent import RAGAgent
            st.session_state.agent = RAGAgent()
            st.session_state.index_loaded = (
                st.session_state.agent.index is not None
                and st.session_state.agent.index.ntotal > 0
            )
    return st.session_state.agent


# ── Badge helpers ─────────────────────────────────────────────────────────────

BADGE_CLASSES = {1: "badge-1", 2: "badge-2", 3: "badge-3", 4: "badge-4", 5: "badge-5"}


def _stage_badge(stage: int, label: str) -> str:
    cls = BADGE_CLASSES.get(stage, "badge-5")
    return f'<span class="stage-badge {cls}">{label}</span>'


# ── Sidebar ───────────────────────────────────────────────────────────────────

def _render_sidebar():
    with st.sidebar:
        st.markdown("## 🧠 RAG Failover Agent")
        st.markdown("---")

        # API key input
        st.markdown("### 🔑 Gemini API Key")
        api_key = st.text_input(
            "Enter your Gemini API key",
            type="password",
            placeholder="AIza...",
            key="api_key_input",
        )
        if api_key:
            os.environ["GEMINI_API_KEY"] = api_key
            import config as cfg
            cfg.GEMINI_API_KEY = api_key
            import google.generativeai as genai
            genai.configure(api_key=api_key)

        st.markdown("---")
        st.markdown("### 📂 Upload Documents")
        uploaded = st.file_uploader(
            "Upload PDF or TXT files",
            type=["pdf", "txt", "md"],
            accept_multiple_files=True,
            help="Files will be ingested and indexed automatically.",
        )
        if uploaded and st.button("⚡ Ingest Documents", use_container_width=True):
            import config as cfg
            import ingest as ing

            os.makedirs(cfg.DOCS_DIR, exist_ok=True)
            saved = []
            for uf in uploaded:
                dst = os.path.join(cfg.DOCS_DIR, uf.name)
                with open(dst, "wb") as f:
                    f.write(uf.getbuffer())
                saved.append(dst)

            with st.spinner(f"🔢 Ingesting {len(saved)} file(s)…"):
                ing.ingest_files(saved)

            # Hot-reload the agent's index
            agent = _get_agent()
            agent.reload_index()
            st.session_state.index_loaded = (
                agent.index is not None and agent.index.ntotal > 0
            )
            st.success(f"✅ Ingested {len(saved)} file(s)!")

        st.markdown("---")
        # Pipeline diagram
        st.markdown("### 🔄 Pipeline Stages")
        stages = [
            ("Strict Retrieval", "≥0.75 similarity"),
            ("Broad Retrieval",  "≥0.50 similarity"),
            ("Query Expansion",  "Gemini rephrasing"),
            ("Best-Effort",      "Any context"),
            ("Refusal",          "Out-of-domain"),
        ]
        colors = ["#00c864", "#ffcc00", "#60aaff", "#ff8c00", "#ff4040"]
        for i, (name, desc) in enumerate(stages, start=1):
            st.markdown(
                f"<div class='pipeline-step'>"
                f"<div class='step-num' style='background:{colors[i-1]};color:#0f1117'>{i}</div>"
                f"<div><b style='color:#e0e0e0'>{name}</b><br>"
                f"<span style='font-size:0.75rem;color:#8899aa'>{desc}</span></div>"
                f"</div>",
                unsafe_allow_html=True,
            )

        st.markdown("---")
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.history = []
            st.rerun()


# ── Main chat area ────────────────────────────────────────────────────────────

def _render_history():
    for item in st.session_state.history:
        # User bubble
        st.markdown(
            f"<div class='user-msg'>🧑 <b>You:</b> {item['query']}</div>",
            unsafe_allow_html=True,
        )

        # Bot response with stage badge
        badge_html = _stage_badge(item["stage_reached"], item["stage_label"])
        st.markdown(f"<div class='bot-msg'>", unsafe_allow_html=True)
        st.markdown(badge_html, unsafe_allow_html=True)
        st.markdown(item["answer"])

        # Expanded queries callout
        if item.get("expanded_queries"):
            with st.expander("💡 Gemini-expanded query alternatives"):
                for q in item["expanded_queries"]:
                    st.markdown(f"- {q}")

        # Source chunks
        if item.get("chunks_used"):
            with st.expander(f"📄 Source chunks used ({len(item['chunks_used'])})"):
                st.markdown("<div class='source-panel'>", unsafe_allow_html=True)
                for i, chunk in enumerate(item["chunks_used"], 1):
                    score_bar = "█" * int(chunk["score"] * 10) + "░" * (10 - int(chunk["score"] * 10))
                    st.markdown(
                        f"<div class='chunk-card'>"
                        f"<div class='chunk-header'>[{i}] {chunk['source']}  "
                        f"· Score: {chunk['score']:.3f} [{score_bar}]</div>"
                        f"{chunk['text'][:400]}{'…' if len(chunk['text']) > 400 else ''}"
                        f"</div>",
                        unsafe_allow_html=True,
                    )
                st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("</div>", unsafe_allow_html=True)


def main():
    _init_state()
    _render_sidebar()

    # ── Hero banner ──────────────────────────────────────────────────────────
    st.markdown("""
    <div class="hero-banner">
        <div class="hero-title">🧠 Multi-Stage RAG Failover Agent</div>
        <div class="hero-sub">
            Strict → Broad → Expansion → Best-Effort → Refusal &nbsp;|&nbsp;
            Powered by FAISS + Gemini · Context-only synthesis
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Index status ─────────────────────────────────────────────────────────
    agent = _get_agent()
    n_vecs = agent.index.ntotal if agent.index else 0
    if n_vecs > 0:
        st.markdown(
            f"<div style='color:#00c864;font-size:0.85rem;margin-bottom:16px'>"
            f"✅ Index ready — {n_vecs:,} vectors from your documents</div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            "<div style='color:#ffcc00;font-size:0.85rem;margin-bottom:16px'>"
            "⚠️ No documents indexed yet. Upload files in the sidebar and click "
            "<b>Ingest Documents</b>.</div>",
            unsafe_allow_html=True,
        )

    # ── Chat history ─────────────────────────────────────────────────────────
    _render_history()

    # ── Query input ───────────────────────────────────────────────────────────
    col1, col2 = st.columns([5, 1])
    with col1:
        query = st.text_area(
            "Your question",
            placeholder="Ask anything about your uploaded documents…",
            label_visibility="collapsed",
            height=80,
            key="query_input",
        )
    with col2:
        st.markdown("<div style='height:20px'></div>", unsafe_allow_html=True)
        ask = st.button("Ask 🚀", use_container_width=True, type="primary")

    if ask and query.strip():
        if not os.environ.get("GEMINI_API_KEY") and not __import__("config").GEMINI_API_KEY:
            st.error("⚠️ Please enter your Gemini API key in the sidebar first.")
            return

        with st.spinner("🔍 Running failover pipeline…"):
            result = agent.run(query.strip())

        st.session_state.history.append(result.to_dict())
        st.rerun()


if __name__ == "__main__":
    main()
