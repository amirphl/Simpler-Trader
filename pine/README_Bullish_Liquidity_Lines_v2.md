# Bullish Liquidity Lines — Levels 1 & 2

`Bullish_Liquidity_Lines_v2.pine` is a single TradingView Pine Script v6 overlay. It shares one bullish-pivot and market-structure engine, then computes two independent liquidity models with separate registries, IDs, colors, labels, and scenarios.

Pivot IDs remain stored because liquidity lines and scenarios reference them. When pivot markers are enabled, hunted markers are reclaimed before allocating new ones; pivot markers, liquidity IDs, scenario markers, and (where applicable) zone markers have separate 500-label retention limits. The combined label allowance assumes the destination platform supports the higher declared limit.

## Chart output and styling

- **Level 1** uses its own visibility, width, confirmed-line color, pending/forming-line color, and `L1 #id` midpoint-label color.
- **Level 2** uses independent controls and `L2 #id` midpoint labels. Its default confirmed color is fuchsia and its pending/forming color is yellow, so it is visually distinct from Level 1.
- Both line types are diagonal: they connect the older pivot low directly to the newer pivot low and do not extend right.
- Both IDs are independently increasing. A Level 1 `#4` and Level 2 `#4` are different lines.

### Overlap and visual hierarchy

The overlay deliberately renders broad structural context first and detailed liquidity later. BoS ranges are thick and slightly transparent; iCHoCH ranges are thin and dotted; Level 1 lines are wider and translucent; Level 2 lines are thin and opaque. Because liquidity lines are created after structural drawings, a thin liquidity line remains visible where it crosses a thicker background line.

Line-ID labels and scenario labels each use a per-bar vertical stack, so multiple labels created at the same bar do not occupy exactly the same price coordinate. The overlay's pivot-marker lane defaults to 24 ticks from the candle, outside the default 12-tick lane shared by the standalone and combined pivot detectors. Adjust their offsets when using both together to keep their markers separate.

TradingView controls object order **between separate indicators** according to the chart's indicator order; Pine cannot force that global z-order. When two scripts intentionally draw the identical level, keep the standalone structure detector above the liquidity overlay in the chart's indicator list. The default widths, transparency, line styles, and marker lanes still make the two drawings distinguishable in either order.

## Shared definitions

Bullish pivots are pending, then confirmed or invalidated. A liquidity line is pending/forming, then confirmed or removed. A scenario is pending, then confirmed or rejected.

A pair is valid only when its older pivot candle precedes the newer candle, the newer low is higher, the two candle ranges overlap, and its state sequence is `PENDING → ALIVE` or `ALIVE → ALIVE`. A newer pending pivot cannot be the second pivot.

The required sweep high is the maximum high from the older pivot candle through the newer pivot candle, inclusive. If the newer pivot supplies that high, it counts as swept on that candle even under strict-touch mode. If the older low and required high are both hit on one candle, the shared ambiguity-policy input determines the outcome because OHLC cannot establish their intrabar order.

BoS sections begin at the BoS level-origin while it forms; iCHoCH sections begin at their structural candle. Sections are strictly non-overlapping: a newer pending BoS closes the preceding iCHoCH or confirmed BoS at the candle before the newer origin. A preceding iCHoCH stays provisional while the BoS origin can move; its endpoint, liquidity pairs, and representative are updated with that origin. Liquidity matching does not restrict bullish pivots by the structural direction of their section.

## Level 1: within-section liquidity

Level 1 considers all eligible bullish pivots inside one BoS or iCHoCH section. It sorts them by actual pivot candle and performs a newest-to-oldest, non-overlapping greedy pairing pass.

The newest open section is provisional: it is cleared and reconstructed on every completed candle. A closed section is reconstructed once on the next completed bar, after its closing candle's pivot transitions, and then frozen. An iCHoCH whose following BoS is unresolved is rebuilt provisionally until that BoS resolves, then finalized on the next completed bar. A pair that disappears and reappears while its section is open retains its Level 1 ID.

Before a Level 1 line confirms, if its older pivot `P` was the newer pivot of another Level 1 line in the same section, that predecessor line is removed. This predecessor-pivot rule is derived again during every open-section rebuild; it is not a permanent global block and cannot depend on discovery order.

### Level 1 line lifecycle

For a candidate pair, the line joins the older pivot low to the newer, higher pivot low. Its **liquidity level** is the older pivot low. Its required confirmation level is the greatest high from the older pivot candle through the newer pivot candle, inclusive.

From the newer pivot candle forward, the first decisive event determines the line:

1. A low at or below the older pivot low arrives first: remove the candidate line.
2. A high at or above the required sweep high arrives first: confirm the line.
3. Neither happens: keep the line provisional (dashed) and continue evaluating it.

If one candle reaches both levels, the default `Remove line` ambiguity policy removes it conservatively. The optional `Use candle direction` policy retains the legacy approximation: bullish means low-first and removes the line, bearish means high-first and confirms it, and a doji removes it. This input applies to both Level 1 and Level 2. When the newer pivot itself holds the required sweep high, that high counts as reached on the newer pivot candle; a simultaneous low uses the same selected ambiguity policy.

An active structural section is rebuilt on every closed bar because a pivot can move, become invalid, or alter the newest-to-oldest pairing. Consequently, a provisional Level 1 line may disappear, appear, or be replaced before its section closes. Final reconstruction is deferred to the next completed bar so the closing candle's final pivot state is included. The resulting lines are then sealed and no longer re-paired by later bars.

## Level 2: cross-section representative liquidity

Level 2 selects exactly one representative from each section: the eligible bullish pivot with the earliest actual pivot candle. It then sorts those representatives by pivot candle and performs the same newest-to-oldest greedy matching pass across representatives from different sections.

Level 2 expresses relationships between structural sections, while Level 1 expresses local relationships inside one section. Level 2 is reordered before the current candle's pivot processing:

- Every representative identity addition, removal, or replacement clears and rematches the complete current Level 2 registry from all current representatives.
- A dirty section whose representative identity is unchanged does not trigger a rematch.
- Full rematching applies to both forming and confirmed records and preserves global newest-to-oldest, non-overlapping greedy pairing. Reappearing keys retain their assigned Level 2 sequence IDs.

Removing a confirmed Level 2 line does not cancel a Type 1 scenario that it already opened. That scenario retains its source-line snapshot and remains pending until its normal rules confirm or reject it.

### Reordering cautions and side effects

Level 1 clears and rebuilds the newest active BoS/iCHoCH section on every completed bar, using the pivot registry available before that bar's pivot processing. Level 2 uses a complete rematch after any representative identity change because replacing one representative can cascade through older greedy partner choices.

The result is intentionally ordering-sensitive but not concurrent: scenarios first observe the previous line registry, reordering then changes the live registry, and current-bar pivot changes are processed last. A current-bar pivot confirmation, invalidation, move, or hunt therefore affects ordinary liquidity pairing on the next completed bar.

For a section that closes on the current structural bar, Level 1 finalization is deferred until the next completed bar, before structure and scenario processing. A preceding iCHoCH remains provisional until its following potential BoS resolves. The closing candle's pivot transitions are therefore included before the section is sealed. If that changes its representative, the following Level 2 pass performs a full rematch.

Removing a line deletes its visual line and ID label and removes its live association. It does not erase its key-to-sequence-ID mapping, so a later reappearing pair uses the same `L2 #id`. It also does not delete an already-pending Type 1 scenario. Conversely, a line added by reordering cannot open a Type 1 scenario until a later bar, because scenario opening occurs before reordering on the current bar.

## Bullish scenarios

Every confirmed line can open one independent bullish scenario when price sweeps its stored older-pivot-low level. Pending/forming lines cannot open scenarios. Level 1 and Level 2 source keys are namespaced, so matching pivot pairs in the two levels can each open their own scenario without collision.

Scenario markers include the source line ID: Level 1 uses `BL1?`, `BL1✓`, and `BL1×`; Level 2 uses `BL2?`, `BL2✓`, and `BL2×`. Scenarios continue independently if a provisional Level 1 source line is later removed during revalidation.

### Scenario algorithm

A scenario is created once per confirmed source-line key, on the first closed candle whose low sweeps the source line's stored liquidity level. The source line supplies an immutable snapshot to the scenario: its namespaced key, Level 1/Level 2 identity, line ID, liquidity level, and sweep bar. The initial marker is `BL1?` or `BL2?`.

While pending, a scenario follows this candle sequence:

```text
source-level sweep → red run → green run → first red candle → bearish-pivot resolution
```

- If the source-level sweep occurs on a red candle, that candle starts the red run. Otherwise the scenario waits for a red candle.
- Consecutive red candles extend the scenario's `sequenceLow` to their lowest low.
- One or more green candles after that form the green run; their lows also contribute to `sequenceLow`.
- The next red candle ends the green run and creates/links a bearish-pivot candidate for that scenario. If that red candle has already swept below `sequenceLow`, the scenario is rejected immediately.
- The linked bearish-pivot lifecycle then resolves the scenario. A valid target break confirms it (`BL?✓`); an invalidated/failed target or a lower-low failure rejects it (`BL?×`). Independently, while no candidate is awaiting resolution, a previously eligible bearish pivot above the source liquidity level can confirm the scenario when its high is hunted.

Type 1 scenario creation and evaluation run before current-bar liquidity reordering and pivot transitions. It therefore reads the prior confirmed-line and alive-pivot registries. A current-bar pivot change affects Type 1 eligibility on the next completed bar; a pending scenario opened from a line later removed by that bar's reorder remains independent.

Doji candles break a partially built red/green sequence and return the scenario to its wait-for-red state. Multiple scenarios may share the same bearish-pivot candidate; each keeps its own state, marker, and source identity.

### Why an already-open scenario survives Level 1 revalidation

Only a **confirmed** Level 1 line can open a scenario. However, that line can belong to the newest open structural section, whose Level 1 output is rebuilt on every closed bar. A subsequent rebuild may remove the line because a pivot moved or was invalidated, pairing changed, or the predecessor-pivot rule applied.

Removing that visual/source-line record does not cancel a scenario that was already opened from it. The scenario is stored separately and never re-reads the Level 1 line registry to decide whether it remains valid. It continues using the snapshot captured at its opening—especially the stored liquidity level and source key—until it confirms or rejects. This preserves the fact that the line was valid and swept at the time the scenario began, while allowing the live open section to show its current revalidated liquidity structure.

The source key is also recorded as already used. Therefore a line with that same key cannot open a second scenario if it later reappears during a rebuild; the original scenario remains the sole lifecycle for that source key.

## Inputs

The script has separate **Level 1 liquidity lines** and **Level 2 liquidity lines** input groups. Each level independently controls visibility, width, confirmed color, pending/forming color, and ID-label color. The **Liquidity line arbitration** input controls ambiguous same-candle outcomes for both levels. Shared pivot, BoS/CHoCH, scenario, and debug inputs affect both levels.

## Limits

The script runs only on confirmed bars. Dynamic historical OHLC reads are limited to Pine's 5,000-bar window; pairs with inaccessible required values do not match. TradingView's declared 500 line/label object limits may prevent all historical output from being displayed on dense charts. This indicator is descriptive and is not a trading recommendation.
