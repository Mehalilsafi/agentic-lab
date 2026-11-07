import json
import os

from dotenv import load_dotenv
from openai import OpenAI

from tools import AVAILABLE_TOOLS, TOOLS

load_dotenv()

client = OpenAI(
    base_url="https://api.groq.com/openai/v1",
    api_key=os.environ["GROQ_API_KEY"],
)

MODEL = "openai/gpt-oss-20b"
MAX_ITERATIONS = 5

SYSTEM_PROMPT = (
    "You are a research assistant. Use search to find relevant pages, "
    "then fetch_page to read the most promising ones before answering. "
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


def run_agent(question: str) -> str:
    # Agent state: created fresh inside the function on every run.
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]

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

        # Stop condition: no tool calls means this is the final answer.
        if not message.tool_calls:
            if finish_reason == "length":
                print("WARNING: the answer was cut off (finish_reason=length)")
            return message.content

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


    return f"Stopped after {MAX_ITERATIONS} iterations without a final answer."


if __name__ == "__main__":
    answer = run_agent("When and where was coffee first cultivated?")
    print("\n========== FINAL ANSWER ==========")
    print(answer)