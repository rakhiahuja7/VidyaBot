"""
Query Guardrail

Rejects questions that are not related
to the uploaded documents by checking
semantic similarity score.
"""

from utils.retriever import get_vector_db

SIMILARITY_THRESHOLD = 1.2
# You can tune this later (0.8 - 1.5)


def is_query_allowed(question):

    db = get_vector_db()

    results = db.similarity_search_with_score(
        question,
        k=1
    )

    if len(results) == 0:
        return False

    document, score = results[0]

    # print(f"\nSimilarity Score : {score}")

    return score < SIMILARITY_THRESHOLD, score