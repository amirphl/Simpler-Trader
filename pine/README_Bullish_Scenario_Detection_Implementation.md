# Bullish Scenario Detection — Implementation Reference

This reference documents the shared bullish-scenario behavior in:

- [`Bullish_Liquidity_Lines_v2.pine`](Bullish_Liquidity_Lines_v2.pine)
- [`Bullish_Scenarios_T2.pine`](Bullish_Scenarios_T2.pine), for its retained Type 1 path

The scripts evaluate closed bars only.

> **Type 2 boundary rule:** This document describes the retained Type 1
> liquidity-line path only. Type 2 zones in
> [`Bullish_Scenarios_T2.pine`](Bullish_Scenarios_T2.pine) use a separate
> state machine: a lower-boundary hunt invalidates a zone in every pending
> state (`WAIT_ABOVE`, `WAIT_ENTRY`, or `WAIT_PIVOT`), including on a candle
> that also hunts a Type 2 target. See
> [`README_Bullish_Scenarios_T2.md`](README_Bullish_Scenarios_T2.md)
> for its complete rules.

## Scope and state

Only a confirmed liquidity line can open a scenario. It does so once, when price sweeps the line's stored older-pivot-low level under `Touch counts as hunt`. Pending/forming lines never qualify; the source line normally remains after the scenario resolves. A Level 1 provisional rebuild can later remove its source line, but an already-open scenario continues independently. Level 1 and Level 2 use only their own confirmed lines, and Level 2 compares to the stored level rather than its diagonal drawing's projected price.

Every scenario is independent and stores its source-line key and immutable source-line sequence ID, sweep bar, combined sequence low, sequence phase, optional linked bearish-pivot ID, state, and one label. Several source lines swept by one candle create separate scenarios. A source-line key can never open a second scenario.

Terminology: scenarios are **pending**, then **confirmed** or **rejected**; a bearish candidate is **pending**, then **confirmed** or **invalidated**. “Waiting” names a pending phase only.

## Red-to-green candidate path

After opening, a scenario progresses through these phases:

1. The pending scenario waits for a red candle. If the liquidity-sweep candle is red, it begins the red run immediately; otherwise that candle is not included in a run.
2. Consecutive red candles form the red run and lower the recorded sequence low.
3. Consecutive green candles then form the green run and continue lowering the same sequence low.
4. The first red candle after the green run ends that run, starts the mirrored bearish-pivot candidate, and is immediately checked against the combined sequence low.
5. The candidate's confirmation rejects the scenario; its invalidation confirms the scenario.

A doji breaks an in-progress red or green run and returns the scenario to its pending red-run phase. A doji before a red run leaves the scenario pending. The lowest low is the minimum of the qualifying red and green runs only: the first red after the green run and all later candles are comparisons against it, not additions to it.

## Lower-low and same-candle arbitration

Once the green run has ended, a candle that sweeps the stored combined sequence low rejects the scenario. This includes the first red that creates the linked bearish candidate and any later candle while it remains pending.

When one candle both invalidates the linked bearish candidate by sweeping its high and sweeps the combined sequence low, candle direction decides the scenario outcome:

- green: confirm (`BL1✓` or `BL2✓`);
- red: reject (`BL1×` or `BL2×`);
- doji: reject (`BL1×` or `BL2×`).

This scenario rule is separate from the detector's fixed candidate arbitration:
for a bearish candidate, green confirms and red/doji invalidate when both its
levels are hunted. The scenario cannot be left unresolved by candidate
arbitration.

## Existing independent confirmation path

The existing third path remains available while a scenario is not pending on its linked candidate: a candle may confirm by sweeping the high of the newest eligible **alive** bearish pivot strictly above the source liquidity level. Pending bearish pivots are excluded. Type 1 evaluates before the current candle's pivot transitions and therefore uses the previously live registry. A pivot confirmed, invalidated, moved, or hunted by the current candle becomes visible to this path on the next completed bar.

## Processing order and chart output

On each closed bar, market structure first supplies any structural source events. Type 1 scenarios then open and advance from the pre-reorder liquidity and pre-pivot registries. Liquidity lines are next reordered, followed by pivot processing and hunted-pivot cleanup. Linked Type 1 scenarios then consume the resulting candidate state, including an immediate confirmation on its creation candle. A pending Type 1 scenario remains independent if its confirmed source line is removed during that bar's reorder. This ordering permits concurrent scenarios to share a candidate while preserving per-scenario lows and labels.

### Ordering and reconciliation cautions

The scripts are single-threaded. “Concurrent scenarios” means several independent records may inspect or share a pivot candidate during the same serial bar pass; it does not mean concurrent execution. Scenario state, line state, and pivot state are separate records, but their visibility is stage-dependent.

- A Type 1 scenario created from a pre-reorder confirmed line is valid even if that line is removed later on the same bar. The scenario retains its stored level, key, line ID, sweep bar, and label state.
- A line added during that bar's Level 1/Level 2 reordering cannot create a Type 1 scenario until a later bar. A removed line cannot open a new scenario after it has been removed.
- Current-bar pivot transitions are not visible to ordinary Type 1 target selection or liquidity matching until the next completed bar. The linked-candidate resolver is intentionally later: it consumes the candidate lifecycle result after pivot processing.
- A source-line key is single-use for scenario opening. If a reordered line later reappears with the same key, it retains its line sequence ID but does not open a duplicate scenario.
- Drawing removal is not logical cancellation. Visuals may disappear after reordering or object-limit trimming while pending scenario records remain active.

These rules prevent partial same-bar registry changes from cancelling or duplicating a scenario, at the cost of intentional one-bar latency for pivot-driven eligibility changes.

### Current implementation cautions

The pipeline is the intended contract, but two Level 2/section-boundary details
need special care in the current implementation. First, localized Level 2
rematching after the newest representative changes can leave a preserved pair
whose representative is selected again by the fresh greedy pass. A full Level
2 rematch is required if global non-overlap and fresh-pass equivalence are
mandatory. Second, a section closed during market-structure processing is
finalized before that bar's pivot pass; because final Level 1 sections are
sealed, its closing-bar pivot transition may not be included on the next bar.
These are implementation defects recorded in `REVIEW_ISSUES.md`, not intended
exceptions to the scenario snapshot or pending-scenario-preservation rules.

Each confirmed source line has an increasing numeric ID displayed at the midpoint of its diagonal pivot-low-to-pivot-low line. Level 1 and Level 2 IDs are independent and use `L1 #id` and `L2 #id`; each level has its own line colors and label color. Scenario labels carry the level and source ID: `BL1? #id`/`BL2? #id` while pending, with the matching `✓` or `×` form when resolved. Pending labels appear at the liquidity sweep; resolved labels move to the unique confirmation or rejection candle, with labels on a shared candle stacked downward. The **Bullish scenarios** inputs control label visibility and colors. Debug output reports pending, confirmed, and rejected counts.
