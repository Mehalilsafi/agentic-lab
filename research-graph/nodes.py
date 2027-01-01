import json
import os

from dotenv import load_dotenv
from openai import BadRequestError, OpenAI
from pydantic import ValidationError

from models import Brief
from state import State
from tools import AVAILABLE_TOOLS, TOOLS

load_dotenv()

client = OpenAI(
    base_url="https://api.groq.com/openai/v1",
    api_key=os.environ["GROQ_API_KEY"],
)

MODEL = "openai/gpt-oss-20b"
MAX_BRIEF_ATTEMPTS = 3

BRIEF_INSTRUCTION = (
    "Now write the final research brief using only the research above. "
    "Return JSON with exactly these fields: "
    "summary (one short paragraph, plain text), "
    "key_points (a list of 3 to 6 plain strings, one sentence each, no objects), "
    "sources (a list of plain strings: only the full URLs of pages you read with fetch_page)."
)

BRIEF_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "brief",
        "strict": True,
        "schema": Brief.model_json_schema(),
    },
}


# Node 1
def call_model(state: State):
    completion = client.chat.completions.create(
        model=MODEL,
        messages=state["messages"],
        tools=TOOLS,
        temperature=0,
        max_completion_tokens=2000,
    )
    message = completion.choices[0].message

    new_message = {"role": "assistant", "content": message.content}
    if message.tool_calls:
        new_message["tool_calls"] = [t.model_dump() for t in message.tool_calls]

    return {
        "messages": [new_message],
        "iteration": state["iteration"] + 1,
    }



def run_tool(name: str, arguments: str) -> str:
    if name not in AVAILABLE_TOOLS:
        return f"Error: there is no tool named '{name}'. Available tools: {list(AVAILABLE_TOOLS)}"

    try:
        args = json.loads(arguments)
    except json.JSONDecodeError:
        return f"Error: the arguments were not valid JSON: {arguments}"

    return AVAILABLE_TOOLS[name](**args)


# Node 2
def run_tools(state: State):
    last_message = state["messages"][-1]

    results = []
    pages = []

    for tool_call in last_message["tool_calls"]:
        name = tool_call["function"]["name"]
        arguments = tool_call["function"]["arguments"]

        result = run_tool(name, arguments)

        results.append({
            "role": "tool",
            "tool_call_id": tool_call["id"],
            "content": result,
        })

        if name == "fetch_page" and not result.startswith("Error"):
            pages.append(json.loads(arguments)["url"])

    return {"messages": results, "pages_read": pages}


# Node 3
def write_brief(state: State):
    # A new list: the instruction is only needed here, so it is not saved in the state.
    messages = state["messages"] + [{"role": "user", "content": BRIEF_INSTRUCTION}]

    for attempt in range(MAX_BRIEF_ATTEMPTS):
        try:
            completion = client.chat.completions.create(
                model=MODEL,
                messages=messages,
                temperature=0,
                max_completion_tokens=2000,
                response_format=BRIEF_FORMAT,
            )
            brief = Brief.model_validate_json(completion.choices[0].message.content or "")
            return {"brief": brief}

        except (BadRequestError, ValidationError) as e:
            print(f"brief attempt {attempt + 1} failed: {e}")
            messages.append({"role": "user", "content": f"Your JSON was rejected: {e}. Write it again."})

    return {"brief": None}
