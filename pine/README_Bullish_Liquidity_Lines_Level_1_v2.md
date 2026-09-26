# Bullish Liquidity Lines — Level 1 v2

`Bullish_Liquidity_Lines_Level_1_v2.pine` is a TradingView Pine Script v6 overlay that detects and preserves historical **Level 1 bullish liquidity**. A Level 1 liquidity line represents an eligible pair of bullish pivots that occurred inside the same market-structure section.

The script is designed as a historical record: a qualifying pair remains forming until its required high is swept; after it becomes final on a completed bar, it is retained even if its pivots are later hunted, invalidated, or displaced by later price action.

## Chart output

- **BoS lines** mark confirmed bullish or bearish breaks of structure, using their configured colors.
- **CHoCH markers** are short lines for the initial CHoCH of a confirmed BoS.
- **Independent CHoCH (iCHoCH) markers** are purple lines that begin at the iCHoCH structural candle and extend while its section remains open.
- **Forming liquidity lines** are orange dashed lines by default. A qualifying pair creates one while it awaits a required high sweep.
- **Historical liquidity lines** are aqua solid lines by default. After confirmation, they run horizontally at the older pivot's low, from its pivot candle to the newer pivot's pivot candle.
- **Pivot markers** are optional: a confirmed pivot is an upward triangle and changes to an × if it is later hunted.

Liquidity matches do not use a diagonal pivot connector and do not extend right.

## Pivot detection

A potential bullish pivot is created after a green candle follows one or more red candles. Its initial level is the lower of the red-run low and the green candle's low. Its confirmation threshold is the red-run high, including the preceding green-run high where applicable.

Each candidate follows this lifecycle:

1. **Pending:** a lower low can move its running pivot level and candle.
2. **Alive:** price hunts the required high under the selected hunt rule.
3. **Invalid:** before confirmation, price hunts the invalidation low. If both levels are hunted on one candle, `If high and low are hunted on same candle` decides the outcome.
4. **Dead/hunted:** after confirmation, a later candle hunts the pivot low. The pivot leaves the live registry, but any recorded historical line remains.

`Touch counts as hunt` selects whether equality is sufficient (`>=` / `<=`) or a strict break is required (`>` / `<`). A pending pivot uses its running-min candle and level until it becomes alive.

## Direction, BoS, and CHoCH

The initial direction is inferred from the net candle direction over `Initial direction window`. A tie is resolved by the oldest non-doji candle in that window.

The structure state machine proceeds as follows:

1. It waits for a candle opposite to the current direction.
2. It starts a **forming BoS**, taking the directional extreme: highest high in an uptrend or lowest low in a downtrend. The potential BoS section opens immediately at that extreme's candle.
3. After a direction-resumption candle, it awaits a hunt of the BoS level. A passing `Minimum swing percent` check confirms the BoS. A failed check closes the potential section.

`Hunt mode` applies either wick or close comparisons for BoS and CHoCH hunts. The initial CHoCH of a confirmed BoS is the counter-trend extreme between the BoS level-origin candle and the candle immediately before the hunt candle; the hunt/confirmation candle is excluded.

## Section boundaries

Only pivots inside the same `LiquiditySection` can be paired. The direction of a section does not restrict pairing: bullish-pivot liquidity can occur in up- or down-structure sections.

| Source | Starts at | Ends at |
| --- | --- | --- |
| Potential / confirmed BoS | Current BoS level-origin candle | A confirmed BoS stays open until the structure reverses. A rejected or invalidated potential BoS ends on the preceding candle. |
| Independent CHoCH (iCHoCH) | Its structural counter-trend-extreme candle | The candle immediately before the next section's structural start. |

When a forming BoS finds a better level, its start moves to the new level-origin candle and the preceding iCHoCH endpoint moves with it. This makes boundaries exclusive, so a boundary candle is not assigned to two sections. Confirmed BoS sections may overlap during one structure; all active confirmed BoS sections close when that structure reverses.

## Level 1 matching rules

When pivot state or a section changes, the script re-evaluates only affected sections. Within each section it collects live, non-hunted candidates whose actual pivot candles fall inside the section, sorts them chronologically, then searches newest-to-oldest for non-overlapping pairs.

A pair is valid only when:

- the older pivot candle is strictly earlier;
- the newer pivot low is higher than the older pivot low;
- the two pivot candles' high-low ranges overlap;
- the state combination is `ALIVE → ALIVE` or `PENDING → ALIVE`.

An `ALIVE → PENDING` pair is not allowed. Once a pivot is used in a pairing pass it cannot be reused in another pair in that pass. A valid pair then calculates its required sweep high: the highest high between the pivots, with both pivot candles included or excluded by the `Include pivot candles in sweep high` setting. The pair displays as a forming line until that high is hunted by the newer pivot candle or a later candle; it then becomes a final historical line. This sweep uses the same `Touch counts as hunt` setting as pivot detection.

## Append-only historical behavior

Each recorded line has an immutable identity made from both candidate IDs and their current pivot-candle positions. This allows a moving pending pivot to create a distinct record after its running minimum moves.

- Existing final historical lines are never deleted or redrawn.
- The same ID/candle pair can be recorded only once.
- Later hunting, invalidation, or section closure does not erase prior output.
- A qualifying pair that has not swept its target high remains forming. Its identity, pivot prices, and sweep high are frozen at qualification time, so later pivot lifecycle changes cannot alter it.
- Re-evaluation can add a newly valid forming or final line, but does not replace old final history.

The result is the union of all Level 1 matches that were valid on confirmed bars, rather than a display of only currently active liquidity.

## Inputs

| Group | Inputs | Purpose |
| --- | --- | --- |
| Pivot detection | Hunt equality, same-candle rule, marker visibility/color/offset/size | Controls pivot confirmation, invalidation, and optional symbols. |
| BoS sections | Direction window, hunt mode, minimum swing, pullback scan inclusion, marker visuals/colors | Controls structure detection and BoS/CHoCH drawing. |
| Liquidity lines | Visibility, width, final/forming colors, pivot-candle sweep inclusion | Controls line appearance and the interval used to calculate the confirmation high. |
| Debug | `Show debug values in Data Window` | Shows direction, BoS/CHoCH values, phase, pivot/section counts, forming/final-line counts, and the latest final-line sequence number. |

## Differences from `Bullish_Liquidity_Lines_Level_1.pine` (v1)

| Area | v1 | v2 |
| --- | --- | --- |
| Liquidity lifetime | Rebuilt section lines and pruned them when a pivot became ineligible or hunted. | Lines are append-only historical records and remain after subsequent pivot changes. |
| Liquidity display | Gray line extended right while its section was active; a gray diagonal pivot connector was also drawn. | Configurable aqua historical line runs only from older to newer pivot; no connector or right extension. |
| Duplicate rule | Suppressed lines sharing the same price level in a section. | Uses an immutable key of both candidate IDs and pivot candles, permitting distinct historical pairs at the same level. |
| Section creation | BoS section began only after BoS confirmation; iCHoCH was created as a closed window. | Potential BoS section opens at formation; iCHoCH opens at its structural candle and stays live until the next section begins. |
| Section endpoints | Closed BoS ranges could include the structural boundary/hunt bar. | Adjacent sections use exclusive structural boundaries: the prior section ends one candle before the next begins. |
| Initial CHoCH range | `Include BoS hunt candle in initial CHoCH range` optionally included the hunt candle. | The input is removed; the hunt/confirmation candle is always excluded. |
| Pair eligibility | A newer pending pivot could pair in some circumstances. | Only `ALIVE → ALIVE` and `PENDING → ALIVE` are valid; a newer pending pivot never pairs. |
| Final-line confirmation | Created immediately when a pair was matched. | Pair first becomes a configurable-color forming line; it becomes final only after its selected high is swept. |
| Data Window | Reported highest active liquidity level and active-line count. | Reports total historical liquidity lines and the last historical-line sequence number. |

## Bullish scenarios after a liquidity sweep

Each final historical liquidity line can open one independent bullish scenario. The scenario engine uses the line's stored liquidity level (the older pivot low); in Level 2, it does not use the plotted diagonal line's projected price.

1. A candle sweeps a final liquidity level using `Touch counts as hunt` and opens a pending scenario. Forming liquidity lines do not qualify.
2. The sweep candle initializes a red-sequence low. Later consecutive red candles can lower that value. The sequence ends on the first green candle or a doji.
3. Before its failure check, the first green candle is included only when `Include first green candle in failure check` is enabled. A doji always receives the normal failure check. After the sequence has ended, every later candle is checked against the recorded low.
4. A sweep below that recorded low fails the scenario. Failure takes precedence if one candle also reaches a bearish-pivot high.
5. Otherwise, any later candle can confirm the scenario by sweeping the high of the newest eligible bearish pivot whose high is above the source liquidity level. Pending bearish pivots contribute their pre-bar running high; alive pivots contribute their final pivot high.

The selected bearish pivot is dynamic: it is the newest eligible pivot immediately before each confirmation candle updates pivot state. An alive target pivot becomes dead under its normal bearish-pivot lifecycle on the same confirmation candle. Pending targets retain their normal lifecycle. A scenario stays pending until it confirms or fails; it never reopens after resolution, and a failed scenario does not delete its underlying historical liquidity line.

Scenario labels use `BL?` for pending, `BL✓` for confirmed, and `BL×` for failed states. Their colors and visibility are configurable in the **Bullish scenarios** input group. Debug output reports pending, confirmed, and failed counts.

For the complete decision log, execution order, and boundary-case reference, see [Bullish Scenario Detection — Implementation Reference](README_Bullish_Scenario_Detection_Implementation.md).

## Interpretation and limits

- A line says a pair met these programmatic rules on a completed bar. It is not a trading signal, entry, stop, target, or recommendation.
- “Bullish” describes the pivot pattern, not necessarily the current market direction.
- The script runs on confirmed bars, so intrabar state is not final.
- With pivot candles excluded, adjacent pivots have no intervening candle and therefore no sweep high; that pair does not create a line. Enable pivot-candle inclusion to evaluate it.
- The declaration allows at most 500 line objects. On dense chart history, TradingView's drawing limit can prevent every historical line from being shown.

## Installation

1. Open TradingView's Pine Editor.
2. Create an indicator and paste in [`Bullish_Liquidity_Lines_Level_1_v2.pine`](Bullish_Liquidity_Lines_Level_1_v2.pine).
3. Save it, add it to the chart, and configure its inputs for the market and timeframe.

Enable the Data Window debug option when validating section boundaries or investigating why a historical line was created.
