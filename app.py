"""
Multi-Tasking Agent - Web UI
Premium Gradio Interface with Dark Theme
"""
import os
from dotenv import load_dotenv
from google import genai
from google.genai import types
from serpapi import GoogleSearch
import gradio as gr

load_dotenv()

# --- Configuration ---
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
SERPAPI_KEY = os.getenv("SERPER_API_KEY")

if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY not found in .env")

client = genai.Client(api_key=GEMINI_API_KEY)
MODEL = "gemini-2.0-flash"

# --- Tools ---
def search_web(query: str) -> str:
    """Search the web for information."""
    try:
        search = GoogleSearch({
            "q": query,
            "api_key": SERPAPI_KEY,
            "num": 5
        })
        results = search.get_dict()
        organic = results.get("organic_results", [])[:3]
        output = []
        for r in organic:
            output.append(f"• **{r.get('title', 'No title')}**: {r.get('snippet', '')[:150]}")
        return "\n".join(output) if output else "No results found."
    except Exception as e:
        return f"Search error: {e}"

tools = [
    types.Tool(function_declarations=[
        types.FunctionDeclaration(
            name="search_web",
            description="Search the web for current information about a topic.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "query": types.Schema(type=types.Type.STRING, description="The search query")
                },
                required=["query"]
            )
        )
    ])
]

def handle_tool_call(tool_call):
    if tool_call.name == "search_web":
        return search_web(tool_call.args.get("query", ""))
    return "Unknown tool"

# --- Agent Logic ---
def run_agent(user_query: str, history: list) -> str:
    """Run the multi-tasking agent on a query."""
    
    system_prompt = """You are a helpful AI assistant that can search the web for information.
When the user asks a question:
1. If you need current information, use the search_web tool.
2. After getting search results, summarize them clearly with formatting.
3. Provide a helpful, concise answer.
Use markdown formatting for better readability."""

    messages = [
        types.Content(role="user", parts=[types.Part(text=user_query)])
    ]
    
    response = client.models.generate_content(
        model=MODEL,
        contents=messages,
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            tools=tools,
            temperature=0.7
        )
    )
    
    if response.candidates[0].content.parts[0].function_call:
        tool_call = response.candidates[0].content.parts[0].function_call
        tool_result = handle_tool_call(tool_call)
        
        messages.append(response.candidates[0].content)
        messages.append(types.Content(
            role="user",
            parts=[types.Part(function_response=types.FunctionResponse(
                name=tool_call.name,
                response={"result": tool_result}
            ))]
        ))
        
        final_response = client.models.generate_content(
            model=MODEL,
            contents=messages,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                tools=tools,
                temperature=0.7
            )
        )
        return final_response.text
    
    return response.text

def chat(message, history):
    """Gradio chat interface handler."""
    try:
        response = run_agent(message, history)
        return response
    except Exception as e:
        return f"❌ Error: {str(e)}"

# --- Premium Theme ---
custom_css = """
.gradio-container {
    font-family: 'Inter', 'Segoe UI', sans-serif !important;
}
.chatbot {
    font-size: 15px !important;
}
.message {
    padding: 12px 16px !important;
    border-radius: 12px !important;
}
footer { display: none !important; }
"""

# --- Gradio Interface ---
with gr.Blocks(
    title="🤖 Multi-Tasking Agent",
    theme=gr.themes.Soft(
        primary_hue="indigo",
        secondary_hue="slate",
        neutral_hue="slate",
    ),
    css=custom_css
) as demo:
    
    gr.Markdown("""
    # 🤖 Multi-Tasking AI Agent
    ### Powered by Gemini 2.0 Flash + Web Search
    
    Ask me anything! I can search the web for current information.
    """)
    
    chatbot = gr.ChatInterface(
        fn=chat,
        examples=[
            "What are the latest AI news today?",
            "Tell me about the HP EliteBook laptop specs",
            "What Telugu movies released recently?",
            "Explain quantum computing in simple terms"
        ],
    )
    
    gr.Markdown("""
    ---
    *Built with ❤️ using Gemini SDK + SerpAPI + Gradio*
    """)

if __name__ == "__main__":
    demo.launch(share=False, server_name="0.0.0.0", server_port=7860)
