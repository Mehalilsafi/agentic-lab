"""Milestone 2.2: see how the state changes. No model here, the nodes are fake."""

from langgraph.graph import END, START, StateGraph

from state import State


def fake_model(state: State):
    print("fake_model sees:", state)
    return {
        "messages": [{"role": "assistant", "content": "please fetch a page"}],
        "iteration": state["iteration"] + 1,
    }


def fake_tools(state: State):
    print("fake_tools sees:", state)
    return {
        "messages": [{"role": "tool", "content": "page text"}],
        "pages_read": ["https://example.com"],
    }


builder = StateGraph(State)
builder.add_node("fake_model", fake_model)
builder.add_node("fake_tools", fake_tools)
builder.add_edge(START, "fake_model")
builder.add_edge("fake_model", "fake_tools")
builder.add_edge("fake_tools", END)
graph = builder.compile()

final_state = graph.invoke({
    "messages": [{"role": "user", "content": "my question"}],
    "pages_read": [],
    "iteration": 0,
    "brief": None,
})

print("\nfinal state:")
for field, value in final_state.items():
    print(f"  {field}: {value}")
