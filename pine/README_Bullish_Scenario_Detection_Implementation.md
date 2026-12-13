# Bullish Scenario Detection — Implementation Reference

This reference documents the shared bullish-scenario behavior in:

- [`Bullish_Liquidity_Lines_v2.pine`](Bullish_Liquidity_Lines_v2.pine)
- [`Bullish_Scenarios_T2.pine`](Bullish_Scenarios_T2.pine), for its retained Type 1 path

Scenario evaluation runs on closed bars only. Open iCHoCH marker endpoints also follow the live candle; this visual update does not advance scenario state.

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

Every scenario is independent and stores its source-line key and immutable source-line sequence ID, sweep bar/time, combined sequence low, low-tracking phase, optional linked bearish-pivot ID, state, label, full-interval price extrema, and optional resolved-region box. Several source lines swept by one candle create separate scenarios. A source-line key can never open a second scenario.

Terminology: scenarios are **pending**, then **confirmed** or **rejected**; a bearish candidate is **pending**, then **confirmed** or **invalidated**. “Waiting” names a pending phase only.

## First-new-candidate path

After the source-sweep bar, a pending scenario links to the first new bearish-pivot candidate created by the detector. It does not require its own red run followed by a green run first. The detector creates a candidate when a red candle follows uninterrupted green candles. Candidates already present on the sweep bar are not linked retroactively.

The sequence-low bookkeeping is unchanged: a red sweep candle initializes `sequenceLow`; otherwise tracking waits for a red candle. Consecutive red candles and the following green candles lower that tracked value. A doji resets unfinished low tracking, but never unlinks a candidate already awaiting resolution.

On the candidate's creation candle, compare its low to the previously tracked `sequenceLow` before including that red candle. A hunt rejects the scenario immediately. If no low is tracked yet, initialize it from that red candle. The candle cannot hunt the low it initializes, including in touch mode; subsequent candles use the configured touch policy. Once linked, the low stays fixed: later candles are comparisons against it, not additions to it.

The candidate's confirmation (low break) rejects the scenario; its invalidation (high break) confirms it, subject to the same-candle arbitration below. Multiple scenarios can share one candidate and retain independent low thresholds.

## Lower-low and same-candle arbitration

Once a new candidate is selected, a candle that sweeps the stored combined sequence low rejects the scenario. This includes the first red that creates the linked bearish candidate and any later candle while it remains pending.

When one candle both invalidates the linked bearish candidate by sweeping its high and sweeps the combined sequence low, candle direction decides the scenario outcome:

- green: confirm (`BL1✓` or `BL2✓`);
- red: reject (`BL1×` or `BL2×`);
- doji: reject (`BL1×` or `BL2×`).

This scenario rule is separate from the detector's fixed candidate arbitration:
a bearish candidate is invalidated whenever both its levels are hunted. The scenario cannot be left unresolved by candidate
arbitration.

## Existing independent confirmation path

The existing third path remains available while a scenario is not pending on its linked candidate: a candle may confirm by sweeping the high of the newest eligible **alive** bearish pivot strictly above the source liquidity level. Pending bearish pivots are excluded. Type 1 evaluates before the current candle's pivot transitions and therefore uses the previously live registry. A pivot confirmed, invalidated, moved, or hunted by the current candle becomes visible to this path on the next completed bar.

## Processing order and chart output

On each closed bar, market structure first supplies any structural source events. Type 1 scenarios then open and advance from the pre-reorder liquidity and pre-pivot registries. Liquidity lines are next reordered, followed by pivot processing and hunted-pivot cleanup. Linked Type 1 scenarios then consume the resulting candidate state, including immediate resolution on its creation candle. Resolved Type 1 rectangles are drawn, then closed Level 1 sections finalize on the same completed bar after all pivot transitions. A pending Type 1 scenario remains independent if its confirmed source line is removed during that bar's reorder. This ordering permits concurrent scenarios to share a candidate while preserving per-scenario lows and labels.

### Ordering and reconciliation cautions

The scripts are single-threaded. “Concurrent scenarios” means several independent records may inspect or share a pivot candidate during the same serial bar pass; it does not mean concurrent execution. Scenario state, line state, and pivot state are separate records, but their visibility is stage-dependent.

- A Type 1 scenario created from a pre-reorder confirmed line is valid even if that line is removed later on the same bar. The scenario retains its stored level, key, line ID, sweep bar, and label state.
- A line added during that bar's Level 1/Level 2 reordering cannot create a Type 1 scenario until a later bar. A removed line cannot open a new scenario after it has been removed.
- Current-bar pivot transitions are not visible to ordinary Type 1 target selection or liquidity matching until the next completed bar. The linked-candidate resolver is intentionally later: it consumes the candidate lifecycle result after pivot processing.
- A source-line key is single-use for scenario opening. If a reordered line later reappears with the same key, it retains its line sequence ID but does not open a duplicate scenario.
- Drawing removal is not logical cancellation. Visuals may disappear after reordering or object-limit trimming while pending scenario records remain active.

These rules prevent partial same-bar registry changes from cancelling or duplicating a scenario, at the cost of intentional one-bar latency for pivot-driven eligibility changes.

### Retrospective ownership changes

A new BoS/iCHoCH origin truncates all older overlapping section windows, even frozen or abandoned potential-BoS windows. Empty sections retain stable IDs but no Level 1 lines or Level 2 representative. Dirty closed windows rebuild before the active section and representative refresh in the liquidity-reorder stage, then finalize after pivots on the same bar. Unchanged frozen windows stay frozen. This prevents retained old pair keys or endpoints from being reused by the new section. The earlier scenario pass still reads its pre-reorder registry; already-open source snapshots and single-use keys survive subsequent source-line removal.

### Level 2 and section finalization

Every representative identity, state, pivot candle, or price change triggers a complete Level 2 rematch, preserving global greedy non-overlap. Open Level 1 sections rebuild before pivot processing. Closed Level 1 sections instead finalize after the current bar's pivot processing, on the same structural closing bar. An iCHoCH whose following potential BoS remains unresolved stays provisional until that BoS resolves, then finalizes after pivots on the resolution bar. Any representative change caused by those final pivot transitions reaches the following bar's Level 2 pass.

Each confirmed source line has an increasing numeric ID displayed at the midpoint of its diagonal pivot-low-to-pivot-low line. Level 1 and Level 2 IDs are independent and use `L1 #id` and `L2 #id`; each level has its own line colors and label color. Scenario labels carry the level and source ID: `BL1? #id`/`BL2? #id` while pending, with the matching `✓` or `×` form when resolved. Pending labels appear at the liquidity sweep; resolved labels move to the unique confirmation or rejection candle, with labels on a shared candle stacked away from the candle. The **Bullish scenarios** inputs control label visibility and colors. Debug output reports pending, confirmed, and rejected counts.

Resolved Type 1 scenarios draw one native Pine box from their sweep candle to their resolution candle, enclosing the full interval's highest high and lowest low. All edges stay horizontal or vertical, so regions remain rectangular. Confirmed and invalidated regions use the corresponding scenario colors with translucent fills. Pending scenarios have no box; resolved boxes freeze even when later candles or source-line reordering change the chart. **Show resolved Type 1 regions** controls these independently of scenario labels.

Both overlays retain up to 500 region boxes in creation order. In the Type 2 overlay, Type 1 rectangles and Type 2 zone boxes share this budget: the oldest box is evicted first, while logical scenario/zone records remain. Evicting a Type 2 box also removes its active label; deleting a zone normally releases its box slot.
