import streamlit as st
import logging

from src.generate import generate_answer

# Optional: reduce Streamlit noise
logging.getLogger("httpx").setLevel(logging.WARNING)

# ---------- Page Config ----------
st.set_page_config(
    page_title="HR Handbook Assistant",
    page_icon="📘",
    layout="centered"
)

# ---------- Custom Styling ----------
st.markdown(
    """
    <style>
        .main {
            padding-top: 2rem;
        }

        .answer-box {
            background-color: #f9fafb;   /* light gray */
            color: #111827;              /* dark text */
            padding: 1.2rem;
            border-radius: 8px;
            border-left: 4px solid #4f46e5;
            font-size: 1rem;
            line-height: 1.6;
        }

        .source-box {
            font-size: 0.9rem;
            color: #374151;              /* muted gray */
            margin-top: 1rem;
        }
    </style>
    """,
    unsafe_allow_html=True
)


# ---------- Header ----------
st.title("📘 HR Handbook Assistant")
st.caption("A Retrieval-Augmented Q&A system built on internal HR policy documents.")

st.divider()

# ---------- Input ----------
question = st.text_input(
    "Ask a question about company HR policies",
    placeholder="e.g. How many sick leaves do employees get?"
)

# ---------- Action ----------
if st.button("Get Answer", type="primary"):
    if not question.strip():
        st.warning("Please enter a question.")
    else:
        with st.spinner("Searching the handbook..."):
            answer = generate_answer(question)

        st.markdown("### Answer")
        st.markdown(
            f"<div class='answer-box'>{answer}</div>",
            unsafe_allow_html=True
        )

# ---------- Footer ----------
st.divider()
st.caption(
    "This assistant answers strictly based on the HR Handbook and "
    "does not use external knowledge."
)
