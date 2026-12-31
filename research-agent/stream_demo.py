import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    base_url="https://api.groq.com/openai/v1",
    api_key=os.environ["GROQ_API_KEY"],
)

stream = client.chat.completions.create(
    model="openai/gpt-oss-20b",
    messages=[
        {"role": "user", "content": "Explain what an AI agent is in one short sentence."},
    ],
    max_completion_tokens=1500,
    stream=True,
)

full_text = ""

for number, chunk in enumerate(stream, start=1):
    # The first chunk in full, to see everything the server sends.
    if number == 1:
        print("--- first chunk, complete ---")
        print(chunk.model_dump_json(indent=2, exclude_none=True))
        print("\n--- every chunk, only the new part ---")

    if not chunk.choices:
        print(number, "no choices")
        continue

    choice = chunk.choices[0]
    print(number, choice.delta.model_dump(exclude_none=True), "| finish_reason:", choice.finish_reason)

    if choice.delta.content:
        full_text += choice.delta.content


print(full_text)
