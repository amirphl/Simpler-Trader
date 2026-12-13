# Closed-Bar Scenario, Liquidity, and Pivot Processing

## Summary

Both richer Pine overlays implement this closed-bar pipeline:

```text
market structure
→ scenario evaluation/creation using the prior liquidity registry
→ liquidity reordering and inactive-Type-2 reconciliation
→ pivot processing and hunted-pivot cleanup
→ linked Type 1 resolution and resolved-region drawings
→ same-bar closed-section Level 1 finalization
```

Market structure remains first so current-bar BoS/CHoCH/iCHoCH events can
supply Type 2 sources. Pending Type 1 scenarios remain independent. Type 2
zones are likewise preserved once they reach `WAIT_PIVOT`; the sole
reconciliation exception is a never-confirmed inactive pivot-origin zone in `WAIT_ABOVE` or
`WAIT_ENTRY`, which may be retired if its source gains live liquidity
membership.

## Implementation changes

- In both `Bullish_Scenarios_T2.pine` and `Bullish_Liquidity_Lines_v2.pine`, Type 1 scenario opening/evaluation runs ahead of liquidity reordering and pivot processing. New Type 1 scenarios use the current pre-reorder confirmed-line registry; newly opened scenarios do not advance beyond creation on that same bar.

- In `Bullish_Scenarios_T2.pine`, Type 2 source creation and existing-zone evaluation run in stage 1:
  - Process structural-source queues and eligible pre-existing pivot sources before line reordering.
  - Evaluate current inactive/pending Type 2 records against the pre-reorder liquidity registry.
  - Preserve each record’s normal confirmation/invalidation behavior.

- Level 1 liquidity for the latest active BoS/iCHoCH section rebuilds in stage 2, using the pre-pivot state for that candle. A section closed during the current structural pass finalizes at the end of that same bar after pivot transitions, including its closing-bar pivot state before sealing. A preceding iCHoCH stays provisional and is rebuilt in stage 2 until the following potential BoS resolves, because its endpoint can move.

- New structural origins truncate all older overlapping windows, including frozen/abandoned potential BoS sections. Empty windows keep IDs but no liquidity output or representative. Dirty closed windows rebuild before the active section and Level 2 refresh in stage 2, then seal again after pivots on the same bar. Unchanged frozen windows remain intact; already-open scenarios retain source snapshots.

- Level 2 reorder support:
  - Every representative identity addition, removal, or replacement removes and recomputes the complete current Level 2 registry, including confirmed and forming records.
  - A representative’s state, pivot candle, or price change also triggers a rematch; an unchanged representative does not.
  - Full rematching preserves global newest-to-oldest greedy pairing; replacing one representative can cascade through older pairs.
  - Preserve existing Type 1 scenarios opened from any removed confirmed Level 2 line as immutable source snapshots; do not cancel or rebind them.
  - Maintain line-key sequence IDs when a key reappears, while removing obsolete drawings and active membership records.

- Inactive pivot-origin Type 2 reconciliation after Level 1/2 reordering:
  - Limit reconciliation to never-confirmed `WAIT_ABOVE` and `WAIT_ENTRY` zones; never delete `WAIT_PIVOT`, previously confirmed, or `INVALIDATED` zones.
  - If an inactive pivot-origin zone’s source now participates in any live bullish liquidity line, delete its drawings, retire its logical record, and release its source identity for future eligibility.
  - If an eligible confirmed alive bullish pivot preceding the current `AWAIT_HUNT` level origin no longer participates in any live liquidity line, create a fresh `T2-OB` zone for it.
  - A source removed by reconciliation may later create a new Type 2 record; it starts with fresh state and `selectionCount = 1`.

- Bearish and bullish pivot transitions, new candidate creation, and hunted-pivot cleanup occur only after scenario creation/evaluation and liquidity reconciliation. Current-bar pivot changes therefore affect ordinary liquidity/scenario eligibility beginning on the next completed bar; linked Type 1 resolution and closed-section finalization consume the final pivot state on the current bar.

- BoS/CHoCH/iCHoCH processing occurs before stage 1. Its current-bar source events are available for scenario creation, while pivot processing follows the ordinary liquidity reorder. Linked Type 1 resolution, region drawing, and closed-section finalization run afterward.

- The Type 2 README, Level 1/2 liquidity README, and shared scenario implementation reference document this pipeline, Level 2 reorder rules, inactive-zone reconciliation, pending-scenario preservation, and next-bar visibility of pivot transitions.

## Test plan

- Verify Type 1 can open from a pre-reorder confirmed Level 1 or Level 2 line, and remains pending if that line is removed during the same bar’s reorder.
- Verify Type 2 `WAIT_ABOVE`/`WAIT_ENTRY` pivot-origin zones are removed when their source gains liquidity membership, then can be recreated as fresh `T2-OB` zones after membership disappears.
- Verify Type 2 `WAIT_PIVOT`, confirmed, and invalidated zones survive liquidity reordering unchanged.
- Verify a newly added Level 2 representative causes complete Level 2 rematching; a changed newest-section representative also triggers a complete rematch.
- Verify confirmed and forming Level 2 drawings/records are removed consistently, while already-pending Type 1 scenarios retain their stored source-line snapshots.
- Verify pivots confirmed, invalidated, moved, or hunted on the current bar do not affect that bar’s ordinary scenario creation or liquidity reorder, but do affect the following bar. Linked Type 1 resolution and closed-section Level 1 finalization consume current-bar pivot state.
- Run Pine static/transpilation validation if available, plus `git diff --check`.


- Verify both overlays link the first new bearish candidate after a Type 1 sweep without a separate red/green prerequisite, retaining low tracking and prior-pivot confirmation.
- Verify confirmed/invalidated Type 1 regions span sweep through resolution, include both endpoint candles in their price extrema, and freeze afterward. Native boxes preserve rectangular geometry.
- Verify Type 1 and Type 2 share a 500-box FIFO retention budget without deleting their logical records.

## Assumptions

- “Inactive Type 1” does not introduce a new Type 1 state: Type 1 remains created only by a confirmed liquidity-line sweep and is immediately pending.
- Reconciliation applies only to inactive pivot-origin Type 2 zones, not structural Type 2 zones.
- Type 1 scenarios, structural Type 2 zones, and Type 2 zones in `WAIT_PIVOT`, previously confirmed, or invalidated are never deleted, relabelled, or rebound by liquidity reordering.
