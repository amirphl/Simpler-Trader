# Bullish Liquidity Lines — Level 1 v2 vs. Level 2 v2

This document compares these TradingView Pine Script v6 indicators:

- [`Bullish_Liquidity_Lines_Level_1_v2.pine`](Bullish_Liquidity_Lines_Level_1_v2.pine)
- [`Bullish_Liquidity_Lines_Level_2_v2.pine`](Bullish_Liquidity_Lines_Level_2_v2.pine)

Both scripts share the same pivot detector, market-structure detector, BoS and iCHoCH section lifecycle, pivot-pair validity tests, and append-only historical output principle. Their material difference is **which pivots are considered for matching**.

## Summary

- **Level 1 v2** finds valid bullish-pivot pairs **within one structural section**.
- **Level 2 v2** first selects one oldest eligible pivot as the representative of each structural section, then finds valid pairs **between different section representatives**.

Therefore, Level 1 answers “which qualifying pivot pairs exist inside this section?”, while Level 2 answers “which qualifying pairs exist among the earliest eligible pivots of separate sections?”

## Functional comparison

| Area | Level 1 v2 | Level 2 v2 |
| --- | --- | --- |
| Liquidity scope | Within a single BoS or iCHoCH section. | Across the representatives of multiple BoS or iCHoCH sections. |
| Pivot candidates | All eligible, live bullish pivots belonging to the current section. | One eligible representative per section: the pivot with the earliest actual pivot candle. |
| Representative concept | None. | Every section caches `representativePivotId`. |
| Matching pass | Re-evaluates each dirty section independently. | Refreshes dirty section representatives, then evaluates all cached representatives in one pass. |
| Pair chronology | Actual pivot-candle chronology within the section. | Actual pivot-candle chronology across section representatives. |
| Pair reuse | A pivot is consumed after being paired during that section's newest-to-oldest greedy pass. | A representative is consumed after being paired during the global newest-to-oldest greedy pass. |
| Line geometry | Horizontal at the older pivot's low, ending at the newer pivot candle. | Diagonal, directly connecting the older and newer representative pivot prices. |
| Sweep confirmation | A qualifying pair is dashed/forming until its selected between-pivots high is swept, then becomes a solid final line. | The same pending-to-final sweep confirmation applies to representative pairs. |
| Bullish scenarios | Opens one scenario per final within-section line; its sweep uses the stored older-pivot-low level. | Opens one scenario per final representative line; its sweep also uses the stored older-pivot-low level, not the diagonal drawing's projection. |
| Historical identity | Candidate IDs plus their pivot-candle positions. | The same candidate-ID plus pivot-candle identity scheme. |
| Historical lifecycle | Append-only; prior lines remain after later pivot changes. | The same append-only behavior. |
| Debug sequence value | Uses a dedicated incrementing sequence counter. | Uses historical-line array size as the one-based sequence value. |

## Shared validity conditions

Both indicators only create a line when the chosen older/newer pair meets every condition below:

1. The older pivot candle is strictly earlier than the newer pivot candle.
2. The newer pivot low is higher than the older pivot low.
3. The two pivot candles' high-low ranges overlap.
4. The state sequence is either `ALIVE → ALIVE` or `PENDING → ALIVE`.
5. The highest high in the configured pivot interval is swept by the newer pivot candle or a later candle. Until then, the pair is a forming line rather than a final historical line.

Neither script allows a newer pending pivot (`ALIVE → PENDING`) to form a match. Both use a pending pivot's current running-min candle and level until confirmation.

## Shared bullish-scenario behavior

Both scripts independently evaluate every final liquidity line once. A sweep of the line's stored older-pivot-low level opens one pending scenario; forming lines do not open scenarios and resolved lines never open a second one.

The sweep candle supplies the initial red-sequence low. Consecutive later red candles may lower it. The sequence ends on the first green candle or doji. `Include first green candle in failure check` controls whether that first green candle may fail the scenario; a doji always receives the ordinary failure check. Once the sequence is over, any later candle that sweeps below the recorded low fails the scenario. Failure wins if a single candle also reaches a confirmation high.

If it has not failed, any later candle may confirm by sweeping the newest eligible bearish-pivot high that is strictly above the liquidity level. The bearish reference is dynamic and evaluated from the pre-bar state: alive pivots use their final pivot high, pending pivots use their running high, and the latest actual pivot candle wins. This pivot reference does not replace BoS/CHoCH/iCHoCH structure lines. Level 2 still evaluates the stored older-pivot-low level, not its diagonal drawing's projected price.

See [Bullish Scenario Detection — Implementation Reference](README_Bullish_Scenario_Detection_Implementation.md) for execution order, design decisions, and exhaustive boundary behavior.

## Shared section behavior

Both levels use the same section definitions:

- A potential BoS section begins as soon as a BoS starts forming, at the current BoS level-origin candle.
- An iCHoCH section begins at its structural counter-trend-extreme candle.
- The prior section ends on the candle immediately before the next section's structural start.
- A BoS that becomes confirmed remains open until structure reversal; multiple confirmed BoS sections may overlap within a structure.
- If a potential BoS finds a better level while forming, its section start moves and the preceding iCHoCH endpoint is adjusted with it.

## Implementation detail: representative refresh in Level 2

Level 2 marks a section's representative as dirty whenever pivot state changes inside that section or when the section itself changes. On refresh, it selects the earliest eligible pivot candle from that section's live pivots. It then performs matching across all non-`na` cached representatives.

The matching pass is rerun when a representative-bearing section is refreshed, even if its selected candidate ID did not change. This matters because a pending candidate can keep its ID while its running-min candle or price changes.

## Practical interpretation

Use **Level 1 v2** to examine local liquidity relationships formed inside one BoS or iCHoCH window. Use **Level 2 v2** when the intended relationship is between the earliest eligible bullish-pivot references of separate structural windows.

Neither indicator is a trading recommendation. Both run on confirmed bars and are subject to TradingView's declared 500-line drawing limit.
