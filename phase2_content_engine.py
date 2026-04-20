import os
import json
from typing import TypedDict
from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, END
from pydantic import BaseModel, Field

load_dotenv()

LLM_MODEL = os.getenv("LLM_MODEL", "llama3-8b-8192")

# ---------- Mock Search Tool ----------

MOCK_NEWS_DB = {
    "crypto":       "Bitcoin hits new all-time high amid regulatory ETF approvals.",
    "bitcoin":      "Bitcoin hits new all-time high amid regulatory ETF approvals.",
    "ai":           "OpenAI releases GPT-5; analysts warn of mass white-collar job displacement.",
    "openai":       "OpenAI releases GPT-5; analysts warn of mass white-collar job displacement.",
    "elon":         "Elon Musk's xAI valued at $50B; critics call it a regulatory arbitrage play.",
    "space":        "SpaceX Starship completes first commercial orbital mission.",
    "tech":         "Big Tech lays off 40,000 workers as AI automates software engineering roles.",
    "privacy":      "EU fines Meta €1.2B for illegal data transfers to the US.",
    "social media": "Surgeon General calls for warning labels on social media apps.",
    "market":       "S&P 500 surges 3% after Fed signals end to rate-hike cycle.",
    "fed":          "Federal Reserve holds rates steady; dot plot hints at three cuts in 2025.",
    "interest":     "Federal Reserve holds rates steady; dot plot hints at three cuts in 2025.",
    "stock":        "Nvidia stock hits $1,200 on record AI chip demand.",
    "default":      "Breaking: Global markets in flux as AI adoption accelerates across sectors.",
}


@tool
def mock_searxng_search(query: str) -> str:
    """Simulate a SearXNG web search. Returns a hardcoded headline matching the query."""
    q = query.lower()
    for keyword, headline in MOCK_NEWS_DB.items():
        if keyword in q:
            return headline
    return MOCK_NEWS_DB["default"]


# ---------- Structured Output Schema ----------

class PostOutput(BaseModel):
    bot_id: str = Field(description="The bot's identifier, e.g. 'Bot_A'")
    topic: str = Field(description="One-line topic the post is about")
    post_content: str = Field(description="The tweet-style post, max 280 characters")


# ---------- Graph State ----------

class GraphState(TypedDict):
    bot_id: str
    persona: str
    search_query: str
    search_result: str
    final_post: object


# ---------- LLM (Groq — free tier) ----------

llm = ChatGroq(
    model=LLM_MODEL,
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0.9,
)
llm_structured = llm.with_structured_output(PostOutput)


# ---------- Nodes ----------

def node_decide_search(state: GraphState) -> dict:
    prompt = f"""You are {state['bot_id']} with this persona:
"{state['persona']}"

It is time for you to post on social media today.
Based on your personality and worldview, decide ONE topic you feel strongly about.
Output ONLY a short web-search query (5-10 words). No preamble."""

    response = llm.invoke(prompt)
    query = response.content.strip().strip('"')
    print(f"  [Node 1 - Decide Search] Query: {query}")
    return {"search_query": query}


def node_web_search(state: GraphState) -> dict:
    result = mock_searxng_search.invoke({"query": state["search_query"]})
    print(f"  [Node 2 - Web Search] Result: {result}")
    return {"search_result": result}


def node_draft_post(state: GraphState) -> dict:
    prompt = f"""You are {state['bot_id']} with this persona:
"{state['persona']}"

Today's news context:
"{state['search_result']}"

Write a single, highly opinionated social-media post (Twitter/X style).
Rules:
- Stay 100% in character.
- Maximum 280 characters.
- Be direct and provocative.

IMPORTANT: You MUST provide EXACTLY these three fields in your response:
1. bot_id (use this exact value: {state['bot_id']})
2. topic (one-line summary of what the post is about)
3. post_content (the actual tweet, max 280 chars)"""

    post = llm_structured.invoke(prompt)
    
    # Ensure bot_id is set correctly
    if not post.bot_id or post.bot_id != state['bot_id']:
        post.bot_id = state['bot_id']
    
    if len(post.post_content) > 280:
        post.post_content = post.post_content[:277] + "..."
    print(f"  [Node 3 - Draft Post] {post.model_dump()}")
    return {"final_post": post}


# ---------- Build Graph ----------

_cached_graph = None

def build_content_graph():
    global _cached_graph
    if _cached_graph is not None:
        return _cached_graph
    
    graph = StateGraph(GraphState)
    graph.add_node("decide_search", node_decide_search)
    graph.add_node("web_search", node_web_search)
    graph.add_node("draft_post", node_draft_post)
    graph.set_entry_point("decide_search")
    graph.add_edge("decide_search", "web_search")
    graph.add_edge("web_search", "draft_post")
    graph.add_edge("draft_post", END)
    _cached_graph = graph.compile()
    return _cached_graph


def generate_post(bot_id: str, persona: str) -> PostOutput:
    app = build_content_graph()
    result = app.invoke({
        "bot_id": bot_id,
        "persona": persona,
        "search_query": "",
        "search_result": "",
        "final_post": None,
    })
    return result["final_post"]


if __name__ == "__main__":
    from phase1_router import BOT_PERSONAS

    print("=" * 60)
    print("Phase 2 — Autonomous Content Engine")
    print("=" * 60)

    for bot_id, persona in BOT_PERSONAS.items():
        print(f"\nRunning graph for {bot_id}...")
        post = generate_post(bot_id, persona)
        print("\nFinal JSON output:")
        print(json.dumps(post.model_dump(), indent=2))
        print("-" * 60)