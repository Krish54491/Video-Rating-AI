"""Combines the three scores into one review and formats it for the page and email."""
from html import escape

WEIGHTS = {"visual": 0.2, "audio": 0.4, "script": 0.4}


def build_review(visual, audio, script, comment=None, rated_by=None):
    """Each part is {"score": 0-10 or None, "issues": [...], "reason": why it's None}."""
    parts = {"visual": visual, "audio": audio, "script": script}
    rated = {name: part["score"] for name, part in parts.items() if part.get("score") is not None}
    total = sum(WEIGHTS[name] for name in rated)
    final = sum(WEIGHTS[name] * score for name, score in rated.items()) / total if rated else None
    return {
        "final_score": None if final is None else round(final, 2),
        "parts": {name: {"score": None if part.get("score") is None else round(part["score"], 2),
                         "issues": part.get("issues", []),
                         "reason": part.get("reason")} for name, part in parts.items()},
        "comment": comment,
        "rated_by": rated_by,
    }


def _lines(review):
    for name, part in review["parts"].items():
        score = f"{part['score']:.2f}" if part["score"] is not None else f"Not rated. {part['reason'] or ''}".strip()
        yield f"{name.capitalize()} Score: {score}"
        for issue in part["issues"]:
            yield f"- {issue}"
    if review["comment"]:
        yield f"AI Comment: {review['comment']}"
    final = review["final_score"]
    yield f"Final Score: {final:.2f}" if final is not None else "Final Score: Not rated"


def as_text(review):
    return "\n".join(_lines(review))


def as_html(review):
    # Escaped because the AI's words end up inside a web page.
    return "\n".join(f"<p>{escape(line)}</p>" for line in _lines(review))
