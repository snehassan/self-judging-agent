# Plan for the search-key experiment (written 2026-12-26, before any run)

**Question.** Search misses facts when the question shares no words with the answer turn. Does indexing model-written keys next to each raw turn fix that?

**Designs**, all 40 conversations, same 4,000-token budget and raw turns shown: `d5ame` (rerun on the same machine), `d5amen` (+ one-turn notes as keys), `d5ameq` (+ later questions as keys).

**Known beforehand.** On seed 0, one-turn notes added a shared word for 0 of 9 facts with no overlap, so we expect `d5amen` to help facts little.

**Step 1, retrieval only (reworded).** Go on to answers only if a key design puts the answer turn in context for at least 8 more of the 80 fact questions than `d5ame`.

**Step 2, answers.** A design succeeds if both hold:
- reworded fact recall is at least 70% (56 of 80);
- recall on the original questions is at most 2 points below `d5ame`.

**Caveat fixed in advance.** The 80 fact questions are 10 facts in 8 conversations each, and we have studied them. A success is a lead to confirm on new facts. Results are also reported per fact.
