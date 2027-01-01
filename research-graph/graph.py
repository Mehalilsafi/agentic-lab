from langgraph.graph import END, START, StateGraph

from nodes import call_model, run_tools, write_brief
from state import State

SYSTEM_PROMPT = (
    "You are a research assistant. Use search to find relevant pages, "
    "then fetch_page to read the most promising ones. "
    "You have a limited budget: read at most 2 pages, then write your final answer. "
    "Do not keep searching once you can answer the question. "
    "Cite the URLs you actually read."
)

builder = StateGraph(State)

# The nodes: who does the work.
builder.add_node("call_model", call_model)
builder.add_node("run_tools", run_tools)
builder.add_node("write_brief", write_brief)

# The edges: what runs next. A straight line for now, with no loop.
builder.add_edge(START, "call_model")
builder.add_edge("call_model", "run_tools")
builder.add_edge("run_tools", "write_brief")
builder.add_edge("write_brief", END)

graph = builder.compile()


if __name__ == "__main__":
    result = graph.invoke({
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "how the llm got invented"},
        ],
        "pages_read": [],
        "iteration": 0,
        "brief": None,
    })

    print("messages in the final state:")
    for message in result["messages"]:
        tools = [t["function"]["name"] for t in message.get("tool_calls", [])]
        print("-", message["role"], tools or f"{len(message['content'])} characters")

    print("\niteration:", result["iteration"])
    print("pages_read:", result["pages_read"])

    brief = result["brief"]
    if brief:
        print("\nsummary:", brief.summary)
        for point in brief.key_points:
            print("-", point)
        print("sources:", brief.sources)
    else:
        print("\nNo brief: every attempt failed.")
