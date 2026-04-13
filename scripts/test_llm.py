from app.llm.context import ContextBuilder
from app.llm.client import LLMClient

builder = ContextBuilder(max_tokens=1000)
fake_chunks = [
    {"text": "Interns get 5 days of paid leave per 6-month contract.", "metadata": {"source_file": "intern_leave__public.md"}, "score": 0.89},
    {"text": "Leave must be requested 2 weeks in advance.", "metadata": {"source_file": "intern_leave__public.md"}, "score": 0.72},
]
ctx = builder.build(fake_chunks)
print("=== Context ===")
print(ctx)
print(f"Tokens: {builder.count_tokens(ctx)}")

print("\n=== LLM call ===")
client = LLMClient()
answer = client.generate("How much leave do interns get?", ctx)
print(answer)
