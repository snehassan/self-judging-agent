"""Instructions that go with every probe, for every design and baseline alike.

Kept in one place so all designs answer probes under exactly the same instructions.
"""

PROBE_INSTRUCTIONS = {
    # Without "commit to a single answer", models list every common option
    # (e.g. "CSV, JSON, XML, Excel...") and match the check by accident.
    "question": "Answer in one short sentence and commit to a single answer.",
    # Without this, models often ask a clarifying question instead of doing the task.
    "task": "Do the task directly. Don't ask clarifying questions; make reasonable assumptions.",
}


def probe_instruction(item: dict) -> str:
    return PROBE_INSTRUCTIONS[item["probe_kind"]]
