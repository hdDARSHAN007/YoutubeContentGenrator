"""
YouTube link -> transcript -> title -> content (LangGraph + Groq Llama 3.3 70B)

Setup:
    uv add langgraph langchain-groq youtube-transcript-api
    export GROQ_API_KEY=your_key        # PowerShell: $env:GROQ_API_KEY="your_key"
Run:
    uv run youtube_graph_groq.py
"""
import re
from typing import TypedDict

from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START, END
from youtube_transcript_api import YouTubeTranscriptApi, NoTranscriptFound

llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0.3)
# Groq's free tier has a tokens-per-minute limit, so keep the transcript short.
MAX_CHARS = 12000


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
    raise ValueError(f"Could not find a video ID in: {url}")


# Node 1: URL -> transcript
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


# Node 2: transcript -> title
def generate_title(state: State) -> State:
    prompt = (
        "Write one clear, catchy title (max 12 words) for a video with this "
        "transcript. Return only the title, no quotes.\n\n"
        "The transcript may be in another language. Write your answer in English. "
        f"Transcript:\n{state['transcript']}"
    )
    return {"title": llm.invoke(prompt).content.strip()}


# Node 3: title + transcript -> content
def generate_content(state: State) -> State:
    prompt = (
        f"Title: {state['title']}\n\n"
        f"Transcript:\n{state['transcript']}\n\n"
        "Using the title and transcript, write a well-structured blog post "
        "that captures the video's key ideas."
        "The transcript may be in another language. Write your answer in English. "
    )
    return {"content": llm.invoke(prompt).content.strip()}


builder = StateGraph(State)
builder.add_node("get_transcript", get_transcript)
builder.add_node("generate_title", generate_title)
builder.add_node("generate_content", generate_content)

builder.add_edge(START, "get_transcript")
builder.add_edge("get_transcript", "generate_title")
builder.add_edge("generate_title", "generate_content")
builder.add_edge("generate_content", END)

graph = builder.compile()


if __name__ == "__main__":
    url = input("YouTube link: ").strip()
    try:
        result = graph.invoke({"url": url})
    except Exception as e:
        print(f"Error: {e}")
    else:
        print("\nTITLE:", result["title"])
        print("\nCONTENT:\n", result["content"])