"""D5 variants: query expansion for the archive search, and the fine-tuned memory writer.

Reworded questions (data/README.md) showed the BM25 archive mostly relied on word overlap
between question and turn: 62% of reworded questions share no word with the answer turn.

Query expansion (d5ax, d5x): before searching, one model call turns the question into
words and phrases the earlier turn might have used (synonyms, likely names, numbers, units).
The model sees only the question, never the conversation, and its output is used only for
the search: the answering model never sees it.
    d5ax  D5a + expansion (isolates the effect: no memory writer)
    d5x   D5  + expansion

Trained writer (d5t, d5r4b): D5 whose memory writer is the fine-tuned Qwen3-4B (D2t). The
adapter was trained on D2r's flat-memory prompts, so these use those prompts and keep
everything in the core layer, which gets the whole memory budget (no working layer).
d5r4b is the same small model without the adapter.
The adapter trained on other conversations of s1-s3: evaluate only on s4/s5:
    python -m bench.evaluate d5r4b d5t --sessions s4_offsite s5_churn_ml
"""
from designs.archive import search_archive, tokenize
from designs.d2_judged_store import MEMORY_SYSTEM
from designs.d2r_reasons import PROPOSE_PROMPT_R, PRUNE_PROMPT_R
from designs.d5_layered import ArchiveMemory, LayeredMemory

EXPAND_PROMPT = """Guess the words an earlier chat message used when it stated the answer to a question.
The question was written later, in different words. Give concrete words the original message
probably contained: technical terms, synonyms, likely names, places, numbers and units.
Do not repeat these instructions.

Example
Question: Where are we sleeping on the second night?
Words: hotel, hostel, guesthouse, airbnb, booked, booking, reservation, room, stay, check-in, night 2, day 2, accommodation

Question: {question}
Words:"""


class ExpandedSearch:
    """Mixin: search the archive with the question plus model-written expansion terms."""

    def expand(self, probe: str) -> str:
        return self.llm(EXPAND_PROMPT.format(question=probe), max_tokens=200, temperature=0.0)

    def search_query(self, probe: str) -> str:
        try:
            extra = self.expand(probe)
        except Exception:  # a failed call falls back to the plain question
            extra = ""
        # The question's own words still count (BM25 sums over distinct words, so
        # repeating them doesn't help); expansion adds the words it might have missed.
        return f"{probe}\n{' '.join(tokenize(extra))}"


class ExpandedArchiveMemory(ExpandedSearch, ArchiveMemory):
    name = "d5ax"


class MergedSearch(ExpandedSearch):
    """Mixin: rank the archive by the question and by the expansion separately, then
    interleave the two rankings, question first (archive.search_archive). Expansion can add
    turns but never push out the question's own best matches, which d5ax's single mixed
    query did (it lost 7 points on the original questions)."""

    def search_query(self, probe: str) -> list[str]:
        try:
            extra = self.expand(probe)
        except Exception:
            extra = ""
        return [probe, " ".join(tokenize(extra))]


# Excerpts come from keyword search over the whole past, including notes the user flagged
# as unverified. Same wording for every design that uses it.
CAUTION_HEADER = ("Excerpts from earlier in the conversation, found by keyword search. They may be "
                  "outdated or unreliable: a later statement overrides an earlier one, and notes "
                  "described as unverified, auto-generated, forwarded from unknown senders or copied "
                  "from old pages are not facts:")


class MergedArchiveMemory(MergedSearch, ArchiveMemory):
    name = "d5am"


class CautiousMergedArchiveMemory(MergedSearch, ArchiveMemory):
    name = "d5amc"
    archive_header = CAUTION_HEADER


class NeighborMergedArchiveMemory(MergedSearch, ArchiveMemory):
    """d5am, plus the turns just before and after the 4 best hits (about the top 2 of each
    query). Costs no extra call; the neighbors take budget from lower-ranked hits."""
    name = "d5amn"
    neighbors_of_top = 4


FOLLOWUP_PROMPT = """A search of an earlier conversation found these excerpts for a question.
<excerpts>
{found}
</excerpts>

Question: {question}

The answer may need something the excerpts only point to: an earlier decision, its reason or
cause, an event, a person or team it depends on or waits for. List words to search the
conversation for next: names, events, causes, and words a message giving the reason would use.
Do not answer the question. Output only the words, separated by commas.
Words:"""


class TwoStepSearch(MergedSearch):
    """Mixin: merged search, then one call reads what was found and names what is still
    missing (a cause, an event, a person); those words become a third ranking, after the
    question and the expansion. Rounds of interleaving keep the first pass's top hits."""

    def followup(self, probe: str, found: str) -> str:
        return self.llm(FOLLOWUP_PROMPT.format(found=found, question=probe), max_tokens=200,
                        temperature=0.0)

    def search_query(self, probe: str) -> list[str]:
        first = super().search_query(probe)
        found = search_archive(first, self.archive, self.archive_budget, self.count)
        if not found:
            return first
        try:
            more = self.followup(probe, found)
        except Exception:
            more = ""
        return first + [" ".join(tokenize(more))]


class TwoStepArchiveMemory(TwoStepSearch, ArchiveMemory):
    name = "d5a2"


class ExpandedLayeredMemory(ExpandedSearch, LayeredMemory):
    name = "d5x"


class SmallWriterLayeredMemory(LayeredMemory):
    name = "d5r4b"
    writer = "qwen3-4b"  # llm.CLUSTER_MODELS

    def __init__(self, budget_tokens: int, **kwargs):
        kwargs.setdefault("core_share", 0.25)
        kwargs.setdefault("work_share", 0.0)
        super().__init__(budget_tokens, **kwargs)

    def _propose_with_model(self, store: str, turns: str) -> str:
        return self.llm(PROPOSE_PROMPT_R.format(store=store, turns=turns), system=MEMORY_SYSTEM,
                        model=self.writer, max_tokens=800, temperature=0.0)

    def _prune_with_model(self, store: str, words: int) -> str:
        return self.llm(PRUNE_PROMPT_R.format(store=store, words=words), system=MEMORY_SYSTEM,
                        model=self.writer, max_tokens=int(self.core_budget * 1.2), temperature=0.0)


class TrainedWriterLayeredMemory(SmallWriterLayeredMemory):
    name = "d5t"
    writer = "qwen3-4b-memwriter"
