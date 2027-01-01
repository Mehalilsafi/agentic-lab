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

MAX_ITERATIONS = 5


# Choice 1, after call_model: does the model want a tool?
def should_continue(state: State):
    last_message = state["messages"][-1]

    if last_message.get("tool_calls"):
        return "run_tools"
    return "write_brief"


# Choice 2, after run_tools: did we reach the limit?
def check_limit(state: State):
    if state["iteration"] >= MAX_ITERATIONS:
        return "write_brief"
    return "call_model"


builder = StateGraph(State)

# The nodes: who does the work.
builder.add_node("call_model", call_model)
builder.add_node("run_tools", run_tools)
builder.add_node("write_brief", write_brief)

# The edges: what runs next. Going back to call_model is the loop.
builder.add_edge(START, "call_model")
builder.add_conditional_edges("call_model", should_continue, ["run_tools", "write_brief"])
builder.add_conditional_edges("run_tools", check_limit, ["call_model", "write_brief"])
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
        print("-", message["role"], tools or f"{len(message['content'] or '')} characters")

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
