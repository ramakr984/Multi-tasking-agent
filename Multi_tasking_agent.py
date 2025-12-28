"""
Multi-Tasking Agent - Simplified Version
Uses Gemini directly with function calling for reliable execution.
"""
import os
from dotenv import load_dotenv
from google import genai
from google.genai import types
from serpapi import GoogleSearch

load_dotenv()

# --- Configuration ---
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
SERPAPI_KEY = os.getenv("SERPER_API_KEY")  # Using same env var

if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY not found in .env")

# Initialize Gemini client
client = genai.Client(api_key=GEMINI_API_KEY)
MODEL = "gemini-2.0-flash"

# --- Tools ---
def search_web(query: str) -> str:
    """Search the web for information."""
    print(f"\n🔍 Searching: {query}")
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
            output.append(f"- {r.get('title', 'No title')}: {r.get('snippet', '')[:150]}")
        return "\n".join(output) if output else "No results found."
    except Exception as e:
        return f"Search error: {e}"

# Define tools for Gemini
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

# Function to handle tool calls
def handle_tool_call(tool_call):
    if tool_call.name == "search_web":
        return search_web(tool_call.args.get("query", ""))
    return "Unknown tool"

# --- Main Agent Loop ---
def run_agent(user_query: str) -> str:
    """Run the multi-tasking agent on a query."""
    
    system_prompt = """You are a helpful AI assistant that can search the web for information.
When the user asks a question:
1. If you need current information, use the search_web tool.
2. After getting search results, summarize them clearly.
3. Provide a helpful, concise answer.
Keep responses focused and under 500 words."""

    messages = [
        types.Content(role="user", parts=[types.Part(text=user_query)])
    ]
    
    print(f"\n📨 Processing: {user_query}")
    
    # First call - may trigger tool use
    response = client.models.generate_content(
        model=MODEL,
        contents=messages,
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            tools=tools,
            temperature=0.7
        )
    )
    
    # Check if the model wants to use a tool
    if response.candidates[0].content.parts[0].function_call:
        tool_call = response.candidates[0].content.parts[0].function_call
        print(f"🔧 Tool called: {tool_call.name}")
        
        # Execute the tool
        tool_result = handle_tool_call(tool_call)
        print(f"📋 Tool result received ({len(tool_result)} chars)")
        
        # Send tool result back to model
        messages.append(response.candidates[0].content)
        messages.append(types.Content(
            role="user",
            parts=[types.Part(function_response=types.FunctionResponse(
                name=tool_call.name,
                response={"result": tool_result}
            ))]
        ))
        
        # Get final response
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

# --- Main ---
if __name__ == "__main__":
    print("=" * 60)
    print("🤖 Multi-Tasking Agent (Gemini + SerpAPI)")
    print("=" * 60)
    
    while True:
        query = input("\n💬 You: ").strip()
        
        if query.lower() in ['quit', 'exit', 'q']:
            print("Goodbye! 👋")
            break
        
        if not query:
            print("Please enter a question.")
            continue
        
        try:
            answer = run_agent(query)
            print(f"\n🤖 Agent:\n{answer}")
        except Exception as e:
            print(f"❌ Error: {e}")
