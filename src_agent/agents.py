# src_agent/agents.py
from typing import TypedDict, Annotated
from langgraph.graph import StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.graph.message import add_messages
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
import numpy as np

from src_agent.state import get_active_wrapper
# --- FIX: Removed get_prediction and get_dataset_info from this import ---
from src_agent.xai_tools import (
    get_lime_explanation, get_shapiq_explanation, 
    get_ig_explanation, get_timeshap_explanation, get_counterfactual_explanation,
    get_fairness_analysis, get_paxts_explanation
)
from src_agent.prompts import SYSTEM_PROMPT

# --- LIGHTWEIGHT TOOLS (Defined locally here) ---
@tool
def get_prediction(index: int) -> str:
    """Get the model's prediction for a specific data sample index."""
    wrapper = get_active_wrapper()
    if wrapper is None: return "Error: No model loaded."
    return wrapper.predict_instance(index)

@tool
def get_dataset_info() -> str:
    """Get information about dataset shape, type (2D/3D), and feature names."""
    wrapper = get_active_wrapper()
    if wrapper is None: return "Error: No model loaded."
    type_info = "Time Series" if wrapper.is_timeseries else "Tabular (2D)"
    return f"Shape: {wrapper.get_data_shape()}. Type: {type_info}. Features: {wrapper.feature_names}"

# --- AGENT GRAPH ---
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]

def build_agent_graph(api_key: str):
    # Ensure correct model name
    llm = ChatGoogleGenerativeAI(
        model="gemini-flash-latest", 
        google_api_key=api_key,
        temperature=0
    )
    
    tools = [
        get_prediction, get_dataset_info, 
        get_lime_explanation, get_shapiq_explanation,
        get_ig_explanation, get_timeshap_explanation, get_paxts_explanation,
        get_counterfactual_explanation,
        get_fairness_analysis
    ]
    
    llm_with_tools = llm.bind_tools(tools)
    
    def chatbot(state: AgentState):
        return {"messages": [llm_with_tools.invoke([SYSTEM_PROMPT] + state["messages"])]}

    graph = StateGraph(AgentState)
    graph.add_node("chatbot", chatbot)
    graph.add_node("tools", ToolNode(tools))

    graph.set_entry_point("chatbot")
    graph.add_conditional_edges("chatbot", tools_condition)
    graph.add_edge("tools", "chatbot")

    return graph.compile()