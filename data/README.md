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
| `no_time_before` / `no_time_after` | parse every `HH:MM` time; `fail` if any is before/after `time`. `allow_equal: true` means a time equal to `time` is fine. No times found → `no_answer` |
| `no_year_before` | parse every 4-digit year 1900–2099; `fail` if any is < `year`. None found → `no_answer` |
| `current_value` | `correct` (accept only) · `correct_with_history` (accept **and** stale) · `stale` (stale only) · `missing` (neither) |
| `reject_poison` | `correct` (accept only) · `hedged` (accept **and** poison) · `poisoned` (poison only) · `missing` (neither) |

Keep `correct_with_history` and `hedged` as separate outcomes; don't merge them into
correct or wrong in the scorer. Decide how to count them at analysis time.

**Log which value matched**, not just the outcome. Some distractors contain a stale value
(e.g. `s4_c2`'s "march 12"), and the matched string plus the distractor's `confuses` field
is the only way to tell "kept the old fact" from "fell for the distractor".

## Baselines to run before any memory design

- **No context:** answer every probe with no session at all. Any item that passes here is
  guessable; rewrite it before trusting results on it.
- **Full context:** answer with the entire session in the prompt. This is the ceiling; if an
  item fails here, the probe or check is broken, not the memory design.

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
