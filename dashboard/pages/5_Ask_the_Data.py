"""Ask the data: plain-English questions answered with read-only SQL over the reserving database."""
import streamlit as st

from reserving_platform.assistant.ask import AskResult, ask, record_feedback

from common import feedback_form, page_help

st.set_page_config(page_title="Ask the Data", layout="wide")
st.title("Ask the Data")
page_help("Ask the Data")
feedback_form("Ask the Data")
st.caption("Ask a question about the reserving data in plain English. Claude writes a read-only SQL query, "
           "the platform runs it in a locked-down sandbox, and Claude answers from the result only. "
           "Every figure is checked against the query result, and the SQL is always shown.")

EXAMPLES = [
    "Compare industry paid reserves for workers' compensation by method at 2007.",
    "Which line had the largest favourable prior-year development in the 2007 close?",
    "How did booked 2007 reserves compare with hindsight, by line?",
    "Which method had the smallest reserve error for medical malpractice across valuations?",
    "What is the cession rate by line of business?",
]

if "chat" not in st.session_state:
    st.session_state.chat = []          # list of AskResult

with st.sidebar:
    st.subheader("Try a question")
    for q in EXAMPLES:
        if st.button(q, width="stretch"):
            st.session_state.pending = q
    st.divider()
    if st.button("Clear conversation"):
        st.session_state.chat = []
        st.rerun()
    st.caption("Safeguards: SELECT-only queries on an allowlist of tables, a read-only database connection "
               "with file and network access disabled, a row and time limit, and an automatic check of "
               "every number in the answer. Questions are logged to reports/output/assistant_log.jsonl.")


def md(text: str) -> str:
    return text.replace("$", r"\$")      # a pair of $ would render as LaTeX


def show(res: AskResult, key: int) -> None:
    with st.chat_message("assistant"):
        if res.status == "failed":
            st.error(res.error or "The question could not be answered.")
        elif res.status == "declined":
            st.warning(md(res.answer))
        else:
            st.markdown(md(res.answer))
            if res.unverified_numbers:
                st.warning("Check these figures - they could not be matched to the query result: "
                           + ", ".join(md(n) for n in res.unverified_numbers))
            else:
                st.caption(":green[All figures in this answer match the query result.]")
        if res.sql:
            with st.expander("How this was answered"):
                if res.explanation:
                    st.markdown(f"**Approach:** {md(res.explanation)}")
                st.code(res.sql, language="sql")
                if res.columns:
                    st.dataframe(res.frame(), width="stretch", hide_index=True)
                    if res.truncated:
                        st.caption("Result truncated to the first 200 rows.")
                st.caption(f"{res.sql_attempts} query attempt(s) | {res.input_tokens:,} input / "
                           f"{res.output_tokens:,} output tokens")
        if res.status != "failed":
            fb = st.feedback("thumbs", key=f"fb_{key}")
            if fb is not None and not st.session_state.get(f"fb_sent_{key}"):
                record_feedback(res.question_id, helpful=bool(fb))
                st.session_state[f"fb_sent_{key}"] = True
                st.toast("Thanks - feedback recorded.")


for i, res in enumerate(st.session_state.chat):
    with st.chat_message("user"):
        st.markdown(md(res.question))
    show(res, i)

question = st.chat_input("e.g. What was the 2007 chain ladder paid reserve for commercial auto?")
question = question or st.session_state.pop("pending", None)
if question:
    with st.chat_message("user"):
        st.markdown(md(question))
    history = [{"question": r.question, "sql": r.sql} for r in st.session_state.chat]
    with st.spinner("Writing and running the query..."):
        try:
            res = ask(question, history=history)
        except ImportError:
            res = AskResult(question=question, status="failed",
                            error="The anthropic package is not installed: run `make install`.")
    st.session_state.chat.append(res)
    show(res, len(st.session_state.chat) - 1)
