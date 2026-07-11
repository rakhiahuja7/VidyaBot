"""
Response Guardrail

Checks whether the generated response
looks reliable.
"""

def is_response_safe(question, context, answer):
    """
    Returns False if the answer indicates
    that no information was found.
    """

    answer = answer.lower()

    blocked_phrases = [
        "i couldn't find",
        "i could not find",
        "not found",
        "i don't know",
        "i do not know",
        "no information",
        "sorry",
        "unable to answer"
    ]

    for phrase in blocked_phrases:
        if phrase in answer:
            return False

    return True