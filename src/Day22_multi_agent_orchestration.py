"""Day 22 - Multi-Agent Orchestration."""

import operator
import os
import re
from typing import Annotated, Literal, TypedDict

from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from pydantic import BaseModel, Field

from Day21_ai_agents_tool_use import create_retail_tools, load_components


class AgentState(TypedDict):
    question: str
    results: Annotated[list[str], operator.add]
    final_answer: str


class RouteDecision(BaseModel):
    agents: list[Literal["support", "order", "inventory"]] = Field(
        description="Agents required to handle the user request."
    )


def create_agents(tools):
    llm = ChatGoogleGenerativeAI(model="gemini-3.8-flash", temperature=0.2)
    tool_map = {tool.name: tool for tool in tools}

    order_tool = tool_map["order_status_lookup"]
    inventory_tool = tool_map["inventory_lookup"]
    support_tool = tool_map["rag_knowledge_search"]

    def order_agent(state: AgentState):
        match = re.search(r"\bC?\d{6}\b", state["question"], re.IGNORECASE)
        if not match:
            return {"results": ["Order agent: Invoice number was not provided."]}
        result = order_tool.invoke({"invoice_no": match.group(0)})
        return {"results": [f"Order Agent:\n{result}"]}

    def inventory_agent(state: AgentState):
        match = re.search(
            r"(?:stock code|product(?: code)?|item)\s*(?:is|:|#)?\s*([A-Za-z0-9-]+)",
            state["question"],
            re.IGNORECASE,
        )
        if not match:
            return {"results": ["Inventory agent: Product stock code was not provided."]}
        result = inventory_tool.invoke({"stock_code": match.group(1)})
        return {"results": [f"Inventory Agent:\n{result}"]}

    def support_agent(state: AgentState):
        result = support_tool.invoke({"question": state["question"]})
        return {"results": [f"Support Agent:\n{result}"]}

    router = llm.with_structured_output(RouteDecision)

    def supervisor(state: AgentState):
        decision = router.invoke([
            (
                "system",
                "You are the RetailMind AI supervisor. Select only the agents needed: "
                "support (product info & store policies), order (order/invoice lookups), "
                "inventory (product/stock code lookups). Select multiple when needed.",
            ),
            ("human", state["question"]),
        ])
        return {"agents": list(dict.fromkeys(decision.agents))}

    def final_supervisor(state: AgentState):
        context = "\n\n".join(state["results"])
        response = llm.invoke([
            (
                "system",
                "You are the final RetailMind AI supervisor. Combine the agent results into one clear answer. "
                "Do not invent missing information, and note when an agent could not find requested details.",
            ),
            (
                "human",
                f"User Question:\n{state['question']}\n\nAgent Results:\n{context}\n\nPrepare the final response.",
            ),
        ])
        return {"final_answer": response.content}

    return llm, supervisor, order_agent, inventory_agent, support_agent, final_supervisor


def build_workflow(supervisor, order_agent, inventory_agent, support_agent, final_supervisor):
    workflow = StateGraph(AgentState)
    workflow.add_node("supervisor", supervisor)
    workflow.add_node("order_agent", order_agent)
    workflow.add_node("inventory_agent", inventory_agent)
    workflow.add_node("support_agent", support_agent)
    workflow.add_node("final_supervisor", final_supervisor)

    workflow.add_edge(START, "supervisor")

    def route_agents(state):
        routes = {"order": "order_agent", "inventory": "inventory_agent", "support": "support_agent"}
        selected = state.get("agents", [])
        if not selected:
            return "final_supervisor"
        return [Send(routes[agent], {"question": state["question"], "results": []}) for agent in selected]

    workflow.add_conditional_edges("supervisor", route_agents)
    workflow.add_edge(["order_agent", "inventory_agent", "support_agent"], "final_supervisor")
    workflow.add_edge("final_supervisor", END)
    return workflow.compile()


def main():
    if not os.getenv("GOOGLE_API_KEY"):
        raise ValueError("GOOGLE_API_KEY environment variable is not set.")

    df, vector_store = load_components()
    tools = create_retail_tools(df, vector_store)
    _, supervisor, order_agent, inventory_agent, support_agent, final_supervisor = create_agents(tools)
    graph = build_workflow(supervisor, order_agent, inventory_agent, support_agent, final_supervisor)

    print("\n========== RETAILMIND AI ==========")
    print("Multi-Agent Orchestration (type 'exit' to stop)")

    while True:
        question = input("\nYou: ").strip()
        if question.lower() == "exit":
            print("Assistant stopped.")
            break
        if not question:
            continue

        result = graph.invoke({"question": question, "results": [], "final_answer": ""})
        print("\nRetailMind AI:")
        print(result["final_answer"])


if __name__ == "__main__":
    main()
