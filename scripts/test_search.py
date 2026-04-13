from app.retrieval.vector_store import ChromaVectorStore
from app.retrieval.search import PolicySearcher

searcher = PolicySearcher(vector_store=ChromaVectorStore())

print("=== Intern asks about exec pay (SHOULD be blocked) ===")
r = searcher.search("How much do executives earn?", user_clearance="public")
print(f"grounded={r.grounded}, top_score={r.top_score}")
for c in r.chunks:
    print(f"  - {c['metadata']['source_file']} (score={c['score']:.3f})")

print("\n=== Exec asks about exec pay (should find it) ===")
r = searcher.search("How much do executives earn?", user_clearance="executive")
print(f"grounded={r.grounded}, top_score={r.top_score}")
for c in r.chunks:
    print(f"  - {c['metadata']['source_file']} (score={c['score']:.3f})")

print("\n=== Public asks about intern leave (should find it) ===")
r = searcher.search("How many leave days do interns get?", user_clearance="public")
print(f"grounded={r.grounded}, top_score={r.top_score}")
