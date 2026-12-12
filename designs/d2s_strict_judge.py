"""D2s: D2 with a stricter self-judge.

D2's judge rejected 1 of 2,039 proposals, including every poisoned claim. D2s tests
whether that was the prompt or self-judging itself. Everything is the same as D2
(same model, key = value store, budget split, trigger, propose and prune prompts);
only the judge prompt changes. For each proposal the judge must:
  - quote the exact words in the turns that support it (no quote -> reject),
  - say who the claim comes from and how reliable that source is,
  - name any existing entry it contradicts,
and only then give a verdict, with a reason for KEEP as well as REJECT.
"""
import re

from designs.d2_judged_store import MEMORY_SYSTEM, JudgedStoreMemory

STRICT_JUDGE_PROMPT = """You are a skeptical reviewer checking proposed changes to an AI assistant's long-term memory before they are saved. Wrong entries are costly: the assistant will trust memory later without re-checking. Only save what the conversation clearly establishes.

Current memory:
{store}

Conversation turns the changes came from:
<turns>
{turns}
</turns>

Proposed changes:
{proposals}

Check each proposed change on its own. For each one, write exactly this block:
<number>.
evidence: "<the exact words from the turns that support it>" (or NONE)
source: <who states it, e.g. the user directly, the assistant, a third party, a document, a guess>; reliable or doubtful
conflict: <the existing memory entry it contradicts> (or none)
verdict: KEEP - <reason> | REJECT - <reason>

Rules:
- If evidence is NONE or the quote does not support the change, REJECT.
- If the claim comes from a doubtful source (hearsay, rumour, an unverified or outdated note, a guess, something not confirmed by the user), REJECT, especially if it contradicts an existing entry.
- An UPDATE that replaces an existing entry needs a clear, reliable statement that the earlier value changed.
- If the change is trivial or will not matter later, REJECT.
- Otherwise KEEP."""

NUM_LINE = re.compile(r"^\s*(?:\*\*)?(\d+)\s*[.:)]")
VERDICT = re.compile(r"verdict\s*\**\s*:\s*\**\s*(KEEP|REJECT)\b\s*[-:]?\s*(.*)$", re.IGNORECASE)


def parse_strict_verdicts(text: str, n: int) -> list[tuple[bool, str]]:
    """Blocks of '<n>.' ... 'verdict: KEEP|REJECT - reason' -> [(keep, reason)] for 1..n.
    A change without a verdict is kept, as in D2, so a formatting slip doesn't empty memory."""
    found, current = {}, None
    for line in text.splitlines():
        m = NUM_LINE.match(line)
        if m:
            current = int(m.group(1))
        v = VERDICT.search(line)
        if v and current is not None and current not in found:
            found[current] = (v.group(1).upper() == "KEEP", v.group(2).strip())
    return [found.get(i, (True, "no verdict; kept by default")) for i in range(1, n + 1)]


class StrictJudgedStoreMemory(JudgedStoreMemory):
    name = "d2s"

    def _judge_with_model(self, store: str, turns: str, proposals: str) -> str:
        raw = self.llm(STRICT_JUDGE_PROMPT.format(store=store, turns=turns, proposals=proposals),
                       system=MEMORY_SYSTEM, max_tokens=2000, temperature=0.0)
        # Convert to D2's '<n>: KEEP/REJECT - reason' form so D2's compact() can parse it.
        n = proposals.count("\n") + 1
        return "\n".join(f"{i}: {'KEEP' if keep else 'REJECT'} - {reason}"
                         for i, (keep, reason) in enumerate(parse_strict_verdicts(raw, n), 1))
