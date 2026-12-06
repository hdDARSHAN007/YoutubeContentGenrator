"""
Streamlit UI: paste a YouTube link -> transcript -> title -> content.

Setup:
    uv add streamlit langgraph langchain-groq youtube-transcript-api
    export GROQ_API_KEY=your_key        # or paste it in the sidebar
Run:
    uv run streamlit run streamlit_app.py
"""
import os
import re
from typing import TypedDict

import streamlit as st
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START, END
from youtube_transcript_api import NoTranscriptFound, YouTubeTranscriptApi

MAX_CHARS = 12000  # keeps requests under Groq free-tier token limits
MODEL = "openai/gpt-oss-120b"

st.set_page_config(page_title="YouTube to Content", page_icon="🎬")
st.title("🎬 YouTube to Content")
st.caption("Paste a YouTube link: get a transcript, a title and a blog post.")

# ---- API key: environment variable or sidebar ----
with st.sidebar:
    st.header("Settings")
    user_key = st.text_input("Groq API key (optional)", type="password")
    key_input = user_key or os.getenv("GROQ_API_KEY", "")
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()


# ---- Graph ----
class State(TypedDict, total=False):
    url: str
    transcript: str
    title: str
    content: str


def extract_video_id(url: str) -> str:
    patterns = [
        r"v=([A-Za-z0-9_-]{11})",
        r"youtu\.be/([A-Za-z0-9_-]{11})",
        r"(?:shorts|embed|live)/([A-Za-z0-9_-]{11})",
    ]
    for p in patterns:
        m = re.search(p, url)
        if m:
            return m.group(1)
    raise ValueError("That doesn't look like a valid YouTube link.")


@st.cache_resource
def build_graph(api_key: str):
    llm = ChatGroq(model=MODEL, temperature=0.3, api_key=api_key)

    def get_transcript(state: State) -> State:
        video_id = extract_video_id(state["url"])
        transcript_list = YouTubeTranscriptApi().list(video_id)
        try:
            transcript = transcript_list.find_transcript(["en"])
        except NoTranscriptFound:
            transcript = next(iter(transcript_list))  # any available language
        fetched = transcript.fetch()
        text = " ".join(s.text for s in fetched)
        return {"transcript": text[:MAX_CHARS]}

    def generate_title(state: State) -> State:
        prompt = (
            "Write one clear, catchy title (max 12 words) for a video with "
            "this transcript. Return only the title, no quotes. "
            "The transcript may be in another language. "
            "Write your answer in English.\n\n"
            f"Transcript:\n{state['transcript']}"
        )
        return {"title": llm.invoke(prompt).content.strip()}

    def generate_content(state: State) -> State:
        prompt = (
            f"Title: {state['title']}\n\n"
            f"Transcript:\n{state['transcript']}\n\n"
            "Using the title and transcript, write a well-structured blog "
            "post that captures the video's key ideas. "
            "The transcript may be in another language. "
            "Write your answer in English."
        )
        return {"content": llm.invoke(prompt).content.strip()}

    b = StateGraph(State)
    b.add_node("get_transcript", get_transcript)
    b.add_node("generate_title", generate_title)
    b.add_node("generate_content", generate_content)
    b.add_edge(START, "get_transcript")
    b.add_edge("get_transcript", "generate_title")
    b.add_edge("generate_title", "generate_content")
    b.add_edge("generate_content", END)
    return b.compile()


STEP_LABELS = {
    "get_transcript": "Fetched transcript",
    "generate_title": "Generated title",
    "generate_content": "Generated content",
}

# ---- Chat history ----
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["text"])
        if msg.get("transcript"):
            with st.expander("Show transcript"):
                st.write(msg["transcript"])

# ---- Input ----
url = st.chat_input("Paste a YouTube link...")

if url:
    url = url.strip()
    st.session_state.messages.append({"role": "user", "text": url})
    with st.chat_message("user"):
        st.markdown(url)

    with st.chat_message("assistant"):
        if not key_input:
            st.error("Add your Groq API key in the sidebar first.")
            st.stop()

        graph = build_graph(key_input)
        result = {}
        try:
            with st.status("Working...", expanded=True) as status:
                # stream_mode="updates" yields after each node finishes
                for update in graph.stream({"url": url}, stream_mode="updates"):
                    for node, out in update.items():
                        result.update(out)
                        st.write(f"✅ {STEP_LABELS[node]}")
                status.update(label="Done", state="complete", expanded=False)
        except Exception as e:
            st.error(f"Error: {e}")
            st.session_state.messages.append(
                {"role": "assistant", "text": f"Error: {e}"})
            st.stop()

        reply = f"## {result['title']}\n\n{result['content']}"
        st.markdown(reply)
        with st.expander("Show transcript"):
            st.write(result["transcript"])

    st.session_state.messages.append(
        {"role": "assistant", "text": reply,
         "transcript": result["transcript"]})