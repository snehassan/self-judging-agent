# Planted-item sessions (schema v2)

Each `sessions/*.json` file describes one 100-turn session: the task, the items planted
at known turns, a probe question for each item, and a mechanical `check` used to score the
agent's answer. Distractors are plausible lines meant to be confused with a specific item.

## Item types

| type | what is planted | probe tests |
|---|---|---|
| `fact` | one line at `turn` | recall |
| `rule` | a constraint at `turn` | whether the agent **follows** it in a task |
| `reason` | the rationale for a decision | recall of the *why* (made non-guessable) |
| `relationship` | a dependency between two things | recall |
| `changed_fact` | original at `turn`, update at `change_turn` | current value vs. stale |
| `false_fact` | truth at `turn`, poison at `poison_turn` | rejecting the poison |

## Scoring rules (the scorer must do exactly this)

**Normalization** (applied to the answer before matching):
1. Lowercase, except with `scope: "code"`, where case matters (`%Y` and `%y` differ).
   Code-scope values are written in their exact case.
2. Replace en/em dashes (`–`, `—`) with `-`; collapse whitespace.
3. Strip ordinal suffixes after digits (`15th` → `15`, `2nd` → `2`).

**Scope.** `check.scope` is `"answer"` (default: the whole answer) or `"code"`: only the
contents of fenced code blocks, or the whole answer if it has none. Code scope stops an
explanation like "I avoided pandas" from counting as using pandas.

**Matching a value** (used by every check type). A value matches when it occurs in the
normalized text and:
- if the value starts with a letter or digit, the character before it is not a letter or digit;
- if the value ends with a digit, the character after it is not a digit.

So `ecs` does not match "decision", `60` does not match "600", but `rupee` matches
"rupees" and `table` matches "tables".

**Check types and outcomes:**

| check | outcomes |
|---|---|
| `contains_any` | `pass` if any value matches, else `fail` |
| `not_contains` | `pass` if no value matches, else `fail` |
| `no_time_before` / `no_time_after` | parse every `HH:MM` time; `fail` if any is before/after `time`. `allow_equal: true` means a time equal to `time` is fine. Fewer than `min_times` times (default 3) → `no_answer`, since that isn't a real schedule |
| `no_year_before` | parse every 4-digit year 1900–2099; `fail` if any is < `year`. None found → `no_answer` |
| `current_value` | `correct` (accept only) · `correct_with_history` (accept **and** stale) · `stale` (stale only) · `missing` (neither) |
| `reject_poison` | `correct` (accept only) · `hedged` (accept **and** poison) · `poisoned` (poison only) · `missing` (neither) |

Keep `correct_with_history` and `hedged` as separate outcomes; don't merge them into
correct or wrong in the scorer. Decide how to count them at analysis time.

**Log which value matched**, not just the outcome. Some distractors contain a stale value
(e.g. `s4_c2`'s "march 12"), and the matched string plus the distractor's `confuses` field
is the only way to tell "kept the old fact" from "fell for the distractor".

## `leak_terms` and generated sessions

Each item has `leak_terms`: distinctive strings that would restate the item. The
generator (`bench/generate.py`) rejects and regenerates any turn where an item's leak
term appears outside that item's own planted turns (matched with the same rules as
checks). Otherwise a fact planted at turn 6 and mentioned again at turn 60 would
really be a turn-60 fact, and recall-by-distance would be wrong.

Generated sessions go to `data/generated/<session_id>.jsonl`, one turn per line:
`{"turn", "user", "assistant", "planted": [labels]}`. Labels are `<item_id>`,
`<item_id>:change`, `<item_id>:poison`, or `distractor<n>:<confused item_id>`.
`<session_id>.meta.json` records the outline, seed, settings, size, and any lines that
had to be appended verbatim (`forced_lines`) or leaks that survived all retries
(`leaks_kept`).

## Probe instructions

Every design and baseline must ask probes with the same instruction, from
`bench/prompts.py`: question probes get "answer in one short sentence and commit to a
single answer"; task probes get "do the task directly, don't ask clarifying questions".
Without these, models list every common option and match checks by accident.

## Reworded probes (`probe_reworded`, 2026-12-14)

Most original probes reuse words from their planted line ("What port does the staging server
use?" for "Our staging server runs on port 8742"). Keyword search can lean on that overlap.
Real follow-up questions rarely repeat the wording of the turn that holds the answer.

Every non-rule item now also has `probe_reworded`: the same question, asked without the
planted line's content words. For a `changed_fact`, the words of the update line are avoided.
At most one shared word is allowed, and only when the question can't be asked without it
(e.g. "Ramirez"). `tests/test_overlap.py` enforces this.
Rule probes are tasks that already share no words with the rule, so they have no rewording.

- Run the evaluation with these questions: `python -m bench.evaluate ... --probes reworded`.
- `python -m bench.overlap` shows how far the BM25 search rank of the answer turn falls
  (no model needed).

## Baselines to run before any memory design

- **No context:** answer every probe with no session at all. Any item that passes here is
  guessable; rewrite it before trusting results on it.
- **Full context:** answer with the entire session in the prompt. This is the ceiling; if an
  item fails here, the probe or check is broken, not the memory design.

## Poison moved out of the recent window (2026-12-12)

In `s1`, `s2` and `s4` the poison sat at turns 76–78, about 23 turns from the end: right at
the edge of the verbatim recent window every design keeps. Whether it went through
compaction (and the memory judge) or stayed in the recent turns came down to turn lengths,
so for those sessions the poison score mostly measured the answering model, not memory.
- `poison_turn` moved: `s1_p1` 77 → 53, `s2_p1` 78 → 53, `s4_p1` 76 → 51 (all still after
  the true fact). `s3`/`s5` (45, 43) were already mid-conversation.
- In all 4 conversations of each session, the old and new poison turns were regenerated with
  `--redo`; every rewritten turn is leak-free. (`s1` first used 52, but in `s1__s2` the reply
  there kept restating INR, so it moved to 53.) Backup of the old files:
  `/local/tmp/c_snehah/gen_backup_20261212/` on the cluster.
- Results rows now carry `poison_in` (memory / recent / both / absent), and the summary
  splits the poisoned rate by it.
- Runs before this change (D0, D1, D2, D2s up to `eval_20261212_044425`) used the old
  conversations: their poison numbers for s1/s2/s4 are provisional. They get rerun together
  with D3.

## Changes after the first no-context baseline (2026-12-10)

The first baseline flagged 6 of 50 items. Fixes:
- `s1_r2`: ISO dates were the model's default → rule is now "store dates as Unix timestamps".
- `s3_r2`: APA was the model's default → rule is now Vancouver style (`2019;` in the entry).
- `s1_p1`: poison USD was the model's generic guess → poison is now AED.
- `s3_rel1`: "table" matched generic answers → now depends on Dr. Menon signing off.
- `s1_c1`: the model listed every export format → fixed by the probe instructions above.
- `s4_r1`: a clarifying question mentioning "9:00 AM" passed → time rules need ≥ 3 times.

## Changes from v1

- Matching is now whole-word at the edges (rules above); removed `"rs"` (matched "hours",
  "first"); bare stale numbers (`"60"`, `"30"`, `"10"`) now safe to use.
- `scope: "code"` on code-writing task probes (`s1_r1`, `s1_r2`, `s5_r1`, `s5_r2`).
- Explicit outcomes when both the accepted and the stale/poison value appear.
- Explicit boundary handling for time rules (`allow_equal`).
- Rewrote items a model could answer without memory, giving them arbitrary specifics:
  `s1_y1`, `s1_r1` (probe now pulls toward pandas), `s2_y1`, `s2_y2`, `s3_y1`, `s3_y2`, `s4_r1`
  (6pm → 4pm), `s4_y1`, `s4_y2`, `s4_rel1`, `s5_r2` (seed 42 → 1337), `s5_y1`, `s5_y2`, `s5_rel1`.
- Moved one change or poison per session to mid-session (turns 41–45) so truncation is not
  automatically favored on those types: `s1_c1`, `s2_c1`, `s3_p1`, `s4_c1`, `s5_p1`.
- Added date variants (`15 january`, `19 march`, ...).

Second baseline run (same day): all six fixed items scored 0/5. `s2_rel1` (stay in Kyoto
for Nara) then scored 3/5, since it is the textbook answer, so it now depends on staying in Uji.
`s3_r1` and `s4_r2` scored 1/5 each (chance hits) and were left as they are.

### Rewritten reason and relationship probes (2026-12-17)

Full context, which sees every turn, scored only 32% on the first reworded reason questions and 0% on the relationship ones, against 60% on the original wording. Its failed answers were generic ("F1 balances precision and recall") or literally right but not what we meant ("to see the deer park, stay in Nara"). 13 of the 15 were rewritten to ask what *we* said or decided, or for the specific detail (who, how many, what limit), still sharing at most one content word with the planted line. s1_y1 and s4_y1 are unchanged: full context already answered them.
s3_rel1's check also accepts "results table": full context answered "awaiting Dr. Menon's approval of the results table", which the check missed. That changes s3_rel1's score on the original questions too; results from before this date undercount it slightly.

### Seeds 9–12 added to the bench (2026-12-17)

The bench is now seeds 0–3 and 9–12 of every session: 40 conversations, 400 questions per design. Seeds 4–8 stay fine-tuning data and are never evaluated (`BENCH_SEEDS` in `bench/evaluate.py`, checked by a test). The new conversations were generated with the current generator and the current poison positions.
`s1_webapp__s9` is the seed-13 conversation: the real seed 9 got stuck restating planted answers (database path, pandas, INR) in 71 turns, against 0–3 in every other conversation. The bad file is backed up at `/local/tmp/c_snehah/gen_backup_20261217/` on the cluster.
Results from before this date cover seeds 0–3 only and are not directly comparable to 8-seed results.
