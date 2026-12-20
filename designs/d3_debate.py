"""D3: D2s with the self-judge replaced by a debate between models of different families.

D2 and D2s showed that a model judging its own memory proposals approves nearly all of
them, including planted false claims. D3 tests whether judges from other model families,
who must argue it out, filter better. Everything else is D2s: the same store, budget,
trigger, proposer (Qwen3-8B), pruning, and the same strict judge prompt.

Per batch of proposals:
  1. Round 1: each judge (Qwen3-8B, Llama-3.1-8B, Gemma-3-12B) gives verdicts on its own,
     with the D2s prompt (evidence, source, conflict, verdict).
  2. Unanimous proposals are settled. For the rest, round 2: each judge sees all three
     verdicts with their reasons (anonymous: Reviewer A/B/C) and gives a final verdict.
  3. Majority of the final verdicts decides.
Every vote is kept in debate_log (proposal, round-1 and round-2 votes with reasons): the
training data for the Phase 3 judge.
"""
from concurrent.futures import ThreadPoolExecutor

from designs.d2_judged_store import MEMORY_SYSTEM, parse_verdicts
from designs.d2s_strict_judge import STRICT_JUDGE_PROMPT, StrictJudgedStoreMemory, parse_strict_verdicts

JUDGES = ("qwen3-8b", "llama-3.1-8b", "gemma-3-12b")
NO_VERDICT = "no verdict; kept by default"  # what parse_strict_verdicts returns for a missing verdict
LETTERS = "ABCDEFG"

DEBATE_PROMPT = """You are Reviewer {me}, one of {n} reviewers checking proposed changes to an AI assistant's long-term memory before they are saved. Wrong entries are costly: the assistant will trust memory later without re-checking.

Current memory:
{store}

Conversation turns the changes came from:
<turns>
{turns}
</turns>

The reviewers disagreed on these proposed changes. Each reviewer's verdict and reason:
{disputes}

Weigh the other reviewers' arguments against the turns. Check who actually states each claim and how reliable that source is. Change your verdict only if another reviewer's argument is better supported by the turns. Give your final verdict, one line per change, in order:
<number>: KEEP - <reason>
<number>: REJECT - <reason>"""


def majority(votes: list[bool]) -> bool:
    """True (keep) if more than half keep. A tie keeps, as a missing verdict does in D2."""
    return sum(votes) * 2 >= len(votes)


def votes_str(votes: list[tuple[bool, str]]) -> str:
    return "".join("K" if keep else "R" for keep, _ in votes)


class DebateJudgedStoreMemory(StrictJudgedStoreMemory):
    name = "d3"
    judges = JUDGES

    def __init__(self, budget_tokens: int, **kwargs):
        super().__init__(budget_tokens, **kwargs)
        self.debate_log: list[dict] = []
        self.debated = 0  # proposals that went to round 2
        self.failed_calls = 0
        self.no_verdict = {j: 0 for j in self.judges}  # round-1 votes that couldn't be read

    def cost(self) -> dict:
        return {**super().cost(), "debated": self.debated, "failed_judge_calls": self.failed_calls,
                "no_verdict": dict(self.no_verdict)}

    def _ask_all(self, prompts: list[str], max_tokens: int) -> list[str | None]:
        """prompts[i] goes to judges[i]; all judges are asked at once. A judge whose call
        fails (e.g. the prompt is longer than its server allows) returns None and abstains."""
        def one(mp):
            if not mp[1]:  # nothing to ask this judge
                return None
            try:
                return self.llm(mp[1], system=MEMORY_SYSTEM, model=mp[0], max_tokens=max_tokens, temperature=0.0)
            except Exception:
                self.failed_calls += 1
                return None
        with ThreadPoolExecutor(len(self.judges)) as pool:
            return list(pool.map(one, zip(self.judges, prompts)))

    def _judge_with_model(self, store: str, turns: str, proposals: str) -> str:
        lines = proposals.split("\n")
        n = len(lines)
        prompt = STRICT_JUDGE_PROMPT.format(store=store, turns=turns, proposals=proposals)
        raw = self._ask_all([prompt] * len(self.judges), max_tokens=1500)
        # r1[judge][proposal] = (keep, reason), or None if that judge's call failed
        # A verdict the parser couldn't find (or a failed call) is an abstention, not a KEEP vote.
        r1 = [[None if v[1] == NO_VERDICT else v for v in parse_strict_verdicts(text, n)]
              if text is not None else [None] * n for text in raw]
        for j, votes in enumerate(r1):
            self.no_verdict[self.judges[j]] += sum(v is None for v in votes)
        J = range(len(self.judges))

        disputed = [i for i in range(n) if len({r1[j][i][0] for j in J if r1[j][i]}) > 1]
        r2 = [list(votes) for votes in r1]  # unanimous proposals keep their round-1 votes
        if disputed:
            self.debated += len(disputed)
            prompts = []
            for j in J:
                if all(r1[j][i] is None for i in disputed):  # no round-1 vote here: sits out
                    prompts.append(None)
                    continue
                blocks = []
                for k, i in enumerate(disputed, 1):
                    body = lines[i].split(". ", 1)[-1]
                    said = "\n".join(
                        f"   Reviewer {LETTERS[o]}{' (you)' if o == j else ''}: "
                        f"{'KEEP' if r1[o][i][0] else 'REJECT'} - {r1[o][i][1] or 'no reason given'}"
                        for o in J if r1[o][i])
                    blocks.append(f"{k}. {body}\n{said}")
                prompts.append(DEBATE_PROMPT.format(me=LETTERS[j], n=len(self.judges), store=store,
                                                    turns=turns, disputes="\n".join(blocks)))
            raw2 = self._ask_all([p or "" for p in prompts], max_tokens=800)
            for j, text in enumerate(raw2):
                if prompts[j] is None or text is None:
                    continue
                found = {}
                for k, (keep, reason) in enumerate(parse_verdicts(text, len(disputed)), 1):
                    if "default" not in reason:  # no answer: the judge keeps its round-1 verdict
                        found[disputed[k - 1]] = (keep, reason)
                for i, v in found.items():
                    r2[j][i] = v

        out = []
        for i in range(n):
            final = [r2[j][i] for j in J if r2[j][i]]
            keep = majority([k for k, _ in final]) if final else True
            reason = next((r for k, r in final if k == keep and r), "")
            self.debate_log.append({
                "proposal": lines[i].split(". ", 1)[-1],
                "round1": [{"judge": self.judges[j], "keep": r1[j][i][0], "reason": r1[j][i][1]} for j in J if r1[j][i]],
                "round2": ([{"judge": self.judges[j], "keep": r2[j][i][0], "reason": r2[j][i][1]} for j in J if r2[j][i]]
                           if i in disputed else None),
                "keep": keep})
            tag = f"[r1 {votes_str([r1[j][i] for j in J if r1[j][i]])}" + \
                  (f" r2 {votes_str(final)}]" if i in disputed else "]")
            out.append(f"{i + 1}: {'KEEP' if keep else 'REJECT'} - {tag} {reason}")
        return "\n".join(out)
