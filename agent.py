import json
import os

from dotenv import load_dotenv
from openai import BadRequestError, OpenAI
from pydantic import ValidationError

from models import Brief
from tools import AVAILABLE_TOOLS, TOOLS

load_dotenv()

client = OpenAI(
    base_url="https://api.groq.com/openai/v1",
    api_key=os.environ["GROQ_API_KEY"],
)

MODEL = "openai/gpt-oss-20b"
MAX_ITERATIONS = 5
MAX_BRIEF_ATTEMPTS = 3

SYSTEM_PROMPT = (
    "You are a research assistant. Use search to find relevant pages, "
    "then fetch_page to read the most promising ones. "
    "You have a limited budget: read at most 2 pages, then write your final answer. "
    "Do not keep searching once you can answer the question. "
    "Cite the URLs you actually read."
)


def run_tool(tool_call) -> str:
    name = tool_call.function.name
    if name not in AVAILABLE_TOOLS:
        return f"Error: there is no tool named '{name}'. Available tools: {list(AVAILABLE_TOOLS)}"

    try:
        args = json.loads(tool_call.function.arguments)
    except json.JSONDecodeError:
        return f"Error: the arguments were not valid JSON: {tool_call.function.arguments}"

    return AVAILABLE_TOOLS[name](**args)


def write_brief(messages: list[dict]) -> Brief | None:
    """Last call: no tools, only turn the research into a Brief."""
    messages.append({
        "role": "user",
        "content": (
            "Now write the final research brief using only the research above. "
            "Return JSON with exactly these fields: "
            "summary (one short paragraph, plain text), "
            "key_points (a list of 3 to 6 plain strings, one sentence each, no objects), "
            "sources (a list of plain strings: only the full URLs of pages you read with fetch_page)."
        ),
    })

    for attempt in range(1, MAX_BRIEF_ATTEMPTS + 1):
        try:
            completion = client.chat.completions.create(
                model=MODEL,
                messages=messages,
                temperature=0,
                max_completion_tokens=2000,
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "brief",
                        "strict": True,
                        "schema": Brief.model_json_schema(),
                    },
                },
            )
            brief = Brief.model_validate_json(completion.choices[0].message.content or "")
        except (BadRequestError, ValidationError) as e:
            # Groq refused the JSON, or Pydantic did. Tell the model why, then try again.
            print(f"attempt {attempt} failed: {e}")
            messages.append({
                "role": "user",
                "content": f"Your JSON was rejected: {e}\nWrite the brief again with all three fields.",
            })
            continue

        print(f"attempt {attempt} worked | prompt_tokens: {completion.usage.prompt_tokens}")
        # The schema allows empty strings, so remove empty key points here.
        brief.key_points = [point for point in brief.key_points if point.strip()]
        return brief

    return None


def run_agent(question: str) -> Brief | None:
    # Agent state: created fresh inside the function on every run.
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]

    pages_read = []

    iteration = 0
    while iteration < MAX_ITERATIONS:
        iteration += 1
        print(f"\n========== iteration {iteration} ==========")

        completion = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=TOOLS,
            temperature=0,
            max_completion_tokens=2000,
        )
        message = completion.choices[0].message
        finish_reason = completion.choices[0].finish_reason
        print(f"finish_reason: {finish_reason} | prompt_tokens: {completion.usage.prompt_tokens} | messages: {len(messages)}")

        # Stop condition: no tool calls means the research is finished.
        if not message.tool_calls:
            messages.append({"role": "assistant", "content": message.content})
            break

        messages.append({
            "role": "assistant",
            "content": message.content,
            "tool_calls": [tool_call.model_dump() for tool_call in message.tool_calls],
        })

        for tool_call in message.tool_calls:
            print(f">>> {tool_call.function.name}({tool_call.function.arguments})")
            result = run_tool(tool_call)
            print(f"    result: {len(result)} characters")
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": result,
            })

            if tool_call.function.name == "fetch_page" and not result.startswith("Error"):
                pages_read.append(json.loads(tool_call.function.arguments)["url"])

    # We get here when the model is done, or when it used all its iterations.
    # Both ways we still write a brief from what was found.
    print("\n========== writing the brief ==========")
    brief = write_brief(messages)

    # Pydantic checks the shape. Only our own code can check that a source was really read.
    if brief:
        for source in brief.sources:
            if source not in pages_read:
                print(f"WARNING: this source was never read: {source}")

    return brief


if __name__ == "__main__":
    brief = run_agent("how the llm got invented ")

    if brief:
        print("\n========== FINAL BRIEF ==========")
        print(brief.summary)

        print("\nKey points:")
        for point in brief.key_points:
            print("-", point)

        print("\nSources:")
        for source in brief.sources:
            print("-", source)
    else:
        print("\nNo brief: every attempt failed.")
