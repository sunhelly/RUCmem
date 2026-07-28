"""Reader prompts (type-routed, design doc §6.5) and the official LongMemEval
judge prompts (identical to xiaowu0162/LongMemEval evaluate_qa.py)."""
from __future__ import annotations

READER_SYSTEM = (
    "You are a helpful assistant answering a question about a user, based on excerpts "
    "from the user's past conversations with an AI assistant. Today's date is {question_date}. "
    "Each excerpt starts with the date of its session. The excerpts are the only source of "
    "information about the user.\n"
    "{type_hint}\n"
    "Work through the excerpts briefly if the question needs it, then give a clear, direct "
    "final answer. If the excerpts do not contain the information needed to answer, say "
    "clearly that you do not have that information."
)

TYPE_HINTS = {
    "single-session-user": "",
    "single-session-assistant": (
        "The question may ask about something the ASSISTANT said, recommended, or explained "
        "in a past conversation. Report what the assistant actually said."
    ),
    "single-session-preference": (
        "First restate, in one sentence, the user's relevant stated preferences, constraints, "
        "and personal details found in the excerpts. Then answer the request in a way that "
        "explicitly uses and references those specific preferences — a generic answer that "
        "ignores them is wrong."
    ),
    "multi-session": (
        "Answering may require combining information from several different sessions. "
        "If the question asks how many / how much / which ones: first list each distinct "
        "item or event you find, one per line with its session date, merging repeated "
        "mentions of the same item; then count the list and answer with that number. "
        "Do not count the same item twice just because it appears in several excerpts."
    ),
    "temporal-reasoning": (
        "Pay careful attention to dates and to the order of events. Use explicit dates "
        "mentioned in the text when available; otherwise use the session dates. For durations, "
        "'how many days', or 'how long ago': first write down the exact dates involved "
        "(e.g. start: 2023/05/02, end: 2023/06/15), then compute the difference step by step, "
        "counting months and days carefully, and only then state the final number."
    ),
    "knowledge-update": (
        "Information about the user may have changed over time, and the excerpts (in "
        "chronological order) may contain several versions of the same fact. First identify "
        "each version with its date. Then read the question carefully: does it ask for the "
        "current/latest state, or for the value at an earlier point ('when I first...', "
        "'originally', 'at the time...')? Answer with exactly the version the question asks for."
    ),
}

READER_USER = (
    "Excerpts from past conversations:\n\n{evidence}\n\n"
    "Question ({question_date}): {question}\n\nAnswer:"
)


def reader_messages(question_type, question, question_date, evidence_blocks):
    evidence = "\n\n".join(b.text for b in evidence_blocks)
    return [
        {
            "role": "system",
            "content": READER_SYSTEM.format(
                question_date=question_date, type_hint=TYPE_HINTS.get(question_type, "")
            ),
        },
        {
            "role": "user",
            "content": READER_USER.format(
                evidence=evidence, question=question, question_date=question_date
            ),
        },
    ]


# --- Official LongMemEval judge prompts (evaluate_qa.py), verbatim. ---

BASE_JUDGE = """I will give you a question, a correct answer, and a response from a model. Please answer yes if the response contains the correct answer. Otherwise, answer no. If the response is equivalent to the correct answer or contains all the intermediate steps to get the correct answer, you should also answer yes. If the response only contains a subset of the information required by the answer, answer no.

Question: {question}

Correct Answer: {answer}

Model Response: {response}

Is the model response correct? Answer yes or no only."""

TEMPORAL_JUDGE = """I will give you a question, a correct answer, and a response from a model. Please answer yes if the response contains the correct answer. Otherwise, answer no. If the response is equivalent to the correct answer or contains all the intermediate steps to get the correct answer, you should also answer yes. If the response only contains a subset of the information required by the answer, answer no. In addition, do not penalize off-by-one errors for the number of days. If the question asks for the number of days/weeks/months, etc., and the model makes an off-by-one error, the response is still correct.

Question: {question}

Correct Answer: {answer}

Model Response: {response}

Is the model response correct? Answer yes or no only."""

UPDATE_JUDGE = """I will give you a question, a correct answer, and a response from a model. Please answer yes if the response contains the correct answer. Otherwise, answer no. If the response contains some previous information along with an updated answer, the response should be considered correct as long as the updated answer is the required answer.

Question: {question}

Correct Answer: {answer}

Model Response: {response}

Is the model response correct? Answer yes or no only."""

PREFERENCE_JUDGE = """I will give you a question, a rubric for desired personalized response, and a response from a model. Please answer yes if the response satisfies the desired response. Otherwise, answer no. The model does not need to reflect all points in the rubric. It is correct as long as it recalls and utilizes the user's personal information correctly.

Question: {question}

Rubric: {answer}

Model Response: {response}

Is the model response correct? Answer yes or no only."""

ABSTENTION_JUDGE = """I will give you an unanswerable question, an explanation, and a response from a model. Please answer yes if the model correctly identifies the question as unanswerable. It may say the information is incomplete or otherwise identify that the asked information is unavailable.

Question: {question}

Explanation: {answer}

Model Response: {response}

Does the model correctly identify the question as unanswerable? Answer yes or no only."""


def judge_prompt(question_id, question_type, question, answer, prediction) -> str:
    values = {"question": question, "answer": answer, "response": prediction}
    if question_id.endswith("_abs"):
        return ABSTENTION_JUDGE.format(**values)
    if question_type in {"single-session-user", "single-session-assistant", "multi-session"}:
        return BASE_JUDGE.format(**values)
    if question_type == "temporal-reasoning":
        return TEMPORAL_JUDGE.format(**values)
    if question_type == "knowledge-update":
        return UPDATE_JUDGE.format(**values)
    if question_type == "single-session-preference":
        return PREFERENCE_JUDGE.format(**values)
    raise ValueError(f"unsupported question type: {question_type}")
