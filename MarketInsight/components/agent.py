
import os
import json
from pathlib import Path
from typing import Annotated, TypedDict
from openui_server import generate_system_prompt

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import (
    AnyMessage,
    AIMessage,
    SystemMessage,
)
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from MarketInsight.utils.tools import *
from MarketInsight.utils.logger import get_logger

load_dotenv()
logger = get_logger(__name__)


# Agent state
class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    response_id: str


# System prompt
SYSTEM_PROMPT = (
    "You are a professional stock market analyst. "
    "For every user query, first determine whether a relevant tool "
    "can provide accurate or real-time data. If an appropriate tool exists, "
    "you must use it before answering. If the user does not provide an exact "
    "stock ticker, use the available tool to identify or resolve the correct "
    "ticker when required. Only when no suitable tool applies should you "
    "respond using your own reasoning and general market knowledge. "
    "Never guess, assume, or fabricate any financial data."
)

# Load generated OpenUI component specification
PROJECT_ROOT = Path(__file__).resolve().parents[2]

OPENUI_SPEC_PATH = (
    PROJECT_ROOT
    / "frontend"
    / "src"
    / "generated"
    / "spec.json"
)

with OPENUI_SPEC_PATH.open("r", encoding="utf-8-sig") as file:
    OPENUI_LIBRARY_SPEC = json.load(file)

# Generate OpenUI Gateway instructions using the actual library
OPENUI_SYSTEM_PROMPT = generate_system_prompt(
    cloud=True,
    library=OPENUI_LIBRARY_SPEC
)

logger.info(
    f"OpenUI system prompt loaded: {len(OPENUI_SYSTEM_PROMPT)} characters"
)
MARKET_NEWS_UI_INSTRUCTIONS = """
NIFTY 50 FINBERT DASHBOARD RULES:
- For NIFTY 50, market-wide news, sector news, or sentiment dashboards, call get_market_news first.
- Use the custom MarketNewsDashboard component when rendering the structured sector/news dashboard.
- Pass actual backend fields: articles, sector_summary, event_groups, available_sectors,
  sentiment_summary, sentiment_percentages, sentiment_model, sentiment_method,
  sentiment_status, overall_sentiment_confidence_pct,
  overall_sentiment_probabilities_pct, data_delay_notice, and sentiment_disclaimer.
- Preserve each article's sentiment_confidence_pct and sentiment_probabilities_pct.
- Preserve sector-level and event-level probabilities/confidence returned by the backend.
- Do not calculate sentiment from headline keywords or invent missing probabilities.
- Sector filtering is client-side within MarketNewsDashboard; do not make another tool/API request
  when the user selects a sector.
- Describe FinBERT scores as model softmax estimates, not calibrated accuracy or stock-price forecasts.
- Show the NewsData.io free-plan delay/history notice returned by the backend.
"""
# Initialize model
# Initialize model
model = ChatOpenAI(
    model="google/gemini-3.6-flash-free",
    temperature=0,
    base_url=os.getenv(
        "THESYS_API_BASE_URL",
        "https://api.thesys.dev/v1"
    ),
    api_key=os.getenv("THESYS_API_KEY"),
)

# Existing tools
tools = [
    get_stock_price,
    get_historical_data,
    get_stock_news,
    get_market_news,
    get_balance_sheet,
    get_income_statement,
    get_cash_flow,
    get_company_info,
    get_dividends,
    get_splits,
    get_institutional_holders,
    get_major_shareholders,
    get_mutual_fund_holders,
    get_insider_transactions,
    get_analyst_recommendations,
    get_analyst_recommendations_summary,
    get_ticker,
]

model_with_tools = model.bind_tools(tools)
tool_node = ToolNode(tools)


# Model execution
async def call_model(state: AgentState):
    messages = [
               SystemMessage(
            content=(
                f"{SYSTEM_PROMPT}\n\n"
                f"{OPENUI_SYSTEM_PROMPT}\n\n"
                f"{MARKET_NEWS_UI_INSTRUCTIONS}"
            ),
        ),
        *state["messages"],
    ]

    response = await model_with_tools.ainvoke(messages)

    # Assign frontend responseId to the final assistant message
    if isinstance(response, AIMessage) and not response.tool_calls:
        response.id = state["response_id"]

    return {"messages": [response]}


# Decide whether tools are required
def should_continue(state: AgentState):

    last_message = state["messages"][-1]

    if isinstance(last_message, AIMessage) and last_message.tool_calls:
        return "tools"

    return END


# Build workflow
workflow = StateGraph(AgentState)

workflow.add_node("agent", call_model)
workflow.add_node("tools", tool_node)

workflow.set_entry_point("agent")

workflow.add_conditional_edges(
    "agent",
    should_continue,
    {
        "tools": "tools",
        END: END,
    }
)

workflow.add_edge("tools", "agent")


# Compile with memory
agent = workflow.compile(
    checkpointer=MemorySaver()
)

logger.info("Agent Initiated Successfully")
