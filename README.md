# Multi-Tasking Agent

A web-search agent built directly on Gemini's native function-calling API (`google-genai`), not an agent framework — the model itself decides when it needs to search the web versus answer from its own knowledge. Ships as both a CLI and a Gradio chat UI.

## What It Does

- Answers questions directly when it can, and calls a `search_web` tool (via SerpApi) when the query needs current information — the decision is made by Gemini itself via function calling, not by keyword-matching in the app code.
- After a search, the results are fed back to the model as context so it can synthesize a clear, formatted answer rather than dumping raw search results.
- Two interfaces sharing the same core logic: `Multi_tasking_agent.py` (terminal chat loop) and `app.py` (Gradio web UI with example prompts and a dark theme).

## End-to-End Flow

```
 User asks a question (CLI input or Gradio chat box)
        │
        ▼
 client.models.generate_content(
     model="gemini-2.0-flash",
     contents=[user_query],
     tools=[search_web],           <- Gemini decides if/when to call this
     system_instruction=<search-when-needed instructions>
 )
        │
        ▼
 response.candidates[0].content.parts[0].function_call
        │
        ├── None -> model answered directly, return response.text
        │
        └── set -> model wants to search
                    │
                    ▼
             search_web(query) -> SerpApi Google search,
             top 3 organic results formatted as bullet points
                    │
                    ▼
             Tool result appended to the conversation as a
             FunctionResponse, sent back to Gemini
                    │
                    ▼
             Second generate_content() call -> Gemini synthesizes
             the final answer using the search results as context
        │
        ▼
 Answer returned to the user (CLI print, or Gradio chat bubble)
```

## Tech Stack

| Layer | Technology |
|---|---|
| LLM + function calling | Google Gemini 2.0 Flash (`google-genai` SDK, native tool-calling) |
| Web search | [SerpApi](https://serpapi.com/) (Google Search engine) |
| Web UI | Gradio |

## Project Layout

```
Multi_tasking_agent.py    CLI version — terminal chat loop
app.py                     Gradio version — same agent logic, web chat UI
requirements.txt           Dependencies
```

## Setup

```bash
pip install -r requirements.txt
```

Create a `.env` file:
```env
GEMINI_API_KEY=your_gemini_api_key_here
SERPAPI_API_KEY=your_serpapi_key_here
```
Get a Gemini key from [aistudio.google.com/app/apikey](https://aistudio.google.com/app/apikey) and a SerpApi key from [serpapi.com/manage-api-key](https://serpapi.com/manage-api-key).

## Running

### CLI
```bash
python Multi_tasking_agent.py
```

### Gradio web UI
```bash
python app.py
```
Opens at `http://localhost:7860`, with example prompts to try (e.g. *"What are the latest AI news today?"*).
