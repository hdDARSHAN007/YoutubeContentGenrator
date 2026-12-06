# ▶️ YouTube to Content

Turn any YouTube video into a **title** and a **blog post**. Paste a link, get the result in your browser.

> 📸 *Add a screenshot here:* `![App screenshot](./screenshot.png)`

## How it works

A **LangGraph** workflow with three nodes sharing one state (`url`, `transcript`, `title`, `content`):

```
        ┌─ transcript provided? ── yes ──┐
START ──┤                                ├─► generate_title ─► generate_content ─► END
        └─ no ─► get_transcript ─────────┘
```

| Node | What it does |
| --- | --- |
| `get_transcript` | Fetches the transcript with `youtube-transcript-api`. Prefers English, falls back to any available language (e.g. Malayalam, Tamil). |
| `generate_title` | Sends the transcript to the LLM and gets back a title. |
| `generate_content` | Uses the title and transcript to write an English blog post. |

A conditional edge at the start checks whether a transcript was already provided. If so, the fetch node is skipped. This is how the **paste-transcript fallback** works.

## Tech stack

Python · LangGraph · LangChain · Groq (`openai/gpt-oss-120b`) · youtube-transcript-api · Streamlit · uv · Streamlit Community Cloud

## Run locally

```bash
git clone https://github.com/hdDARSHAN007/<repo-name>.git
cd <repo-name>
uv sync

# Windows (PowerShell)
$env:GROQ_API_KEY="your_key"
# macOS / Linux
export GROQ_API_KEY="your_key"

uv run streamlit run app.py
```

The model is configurable, so you can swap it if Groq retires one.

## Challenges and fixes

- **Missing API key on Windows:** set it through PowerShell environment variables.
- **Videos with no English captions:** added a language fallback.
- **Retired Groq model** (`llama-3.3-70b-versatile`): switched to `gpt-oss-120b` and made the model configurable.
- **YouTube blocking cloud servers:** added a manual transcript-paste path.
- **`KeyError` on pasted transcripts:** the result state now starts from the inputs.
- **Deployment issues:** fixed the Git remote, GitHub setup and Streamlit secrets.

## Known limitations

- Automatic fetching usually fails on the deployed site because YouTube blocks cloud IPs, so the live version relies on pasting the transcript.
- Transcripts are cut to 12,000 characters, so very long videos are only partly covered.

## Roadmap

- [ ] Chunk long videos with map-reduce
- [ ] More output formats (LinkedIn post, study notes)
- [ ] Screenshot and demo link in this README