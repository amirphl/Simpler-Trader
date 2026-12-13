# Bullish Liquidity Lines — Levels 1 & 2

`Bullish_Liquidity_Lines_v2.pine` is a single TradingView Pine Script v6 overlay. It shares one bullish-pivot and market-structure engine, then computes two independent liquidity models with separate registries, IDs, colors, labels, and scenarios.

Pivot IDs remain stored because liquidity lines and scenarios reference them. When pivot markers are enabled, hunted markers are reclaimed before allocating new ones; pivot markers, liquidity IDs, scenario markers, and (where applicable) zone markers have category retention caps of 500. These caps share the indicator's total 500-label rendering limit; they do not add together. On dense charts the renderer may remove older labels while their logical records remain.

## Chart output and styling

- **Bullish pivots** are visible by default: confirmed alive pivots use `▲`, and hunted pivots change to `×`. Toggle **Show pivot markers** in **Pivot detection** to hide them.
- **BoS, CHoCH, and iCHoCH** visuals are drawn alongside the liquidity lines, using the colors, widths, and offsets in **BoS sections**; no separate structure indicator is required.
- **Level 1** uses its own visibility, width, confirmed-line color, pending/forming-line color, and `L1 #id` midpoint-label color.
- **Level 2** uses independent controls and `L2 #id` midpoint labels. Its default confirmed color is fuchsia and its pending/forming color is yellow, so it is visually distinct from Level 1.
- Both line types are diagonal: they connect the older pivot low directly to the newer pivot low and do not extend right.
- Both IDs are independently increasing. A Level 1 `#4` and Level 2 `#4` are different lines.

### Overlap and visual hierarchy

The purple iCHoCH marker spans its section: an open marker reaches the current candle, including the live candle; a closed marker stops at its section endpoint, immediately before the following section begins.

The overlay deliberately renders broad structural context first and detailed liquidity later. BoS ranges are thick and slightly transparent; iCHoCH ranges are thin and dotted; Level 1 lines are wider and translucent; Level 2 lines are thin and opaque. Because liquidity lines are created after structural drawings, a thin liquidity line remains visible where it crosses a thicker background line.

Line-ID labels and scenario labels each use a per-bar vertical stack, so multiple labels created at the same bar do not occupy exactly the same price coordinate. The overlay's pivot-marker lane defaults to 24 ticks from the candle, outside the default 12-tick lane shared by the standalone and combined pivot detectors. Adjust their offsets when using both together to keep their markers separate.

TradingView controls object order **between separate indicators** according to the chart's indicator order; Pine cannot force that global z-order. When two scripts intentionally draw the identical level, keep the standalone structure detector above the liquidity overlay in the chart's indicator list. The default widths, transparency, line styles, and marker lanes still make the two drawings distinguishable in either order.

## Shared definitions

Bullish candidates are pending, then confirmed (`ALIVE`) or invalidated before confirmation (`INVALID`). A confirmed pivot becomes `DEAD` when its low is hunted. A liquidity line is pending/forming, then confirmed or removed. A scenario is pending, then confirmed or rejected.

A pair is valid only when its older pivot candle precedes the newer candle, the newer low is higher, the two candle ranges overlap, and its older and newer endpoint states are `PENDING → ALIVE`, `ALIVE → ALIVE`, `PENDING → DEAD`, or `ALIVE → DEAD`. A newer pending pivot cannot be the second endpoint, a dead pivot cannot be the older endpoint, and an invalidated unconfirmed candidate is ineligible.

The required sweep high is the maximum high from the older pivot candle through the newer pivot candle, inclusive. If the newer pivot supplies that high, it counts as swept on that candle even under strict-touch mode. If the older low and required high are both hunted on one candle, the line is invalidated.

BoS sections begin at the BoS level-origin while it forms; iCHoCH sections begin at their structural candle. Sections are strictly non-overlapping: a newer pending BoS closes the preceding iCHoCH or confirmed BoS at the candle before the newer origin. A preceding iCHoCH stays provisional while the BoS origin can move; its endpoint, liquidity pairs, and representative are updated with that origin. Liquidity matching does not restrict bullish pivots by the structural direction of their section.

### Retrospective section replacement

Every new BoS/iCHoCH section claims the range beginning at its structural origin, which can precede its detection candle. All older sections intersecting that suffix are truncated to the candle immediately before the new origin, including already-frozen and abandoned potential-BoS sections. A section left empty retains its ID for stable references but loses all Level 1 output and its Level 2 representative; an empty iCHoCH also loses its purple marker.

For example, a potential BoS over `[641..832]` followed by an iCHoCH beginning at 641 leaves the old section empty (`[641..640]`). Its old pairing cannot coexist with the new iCHoCH's pairing.

During the same bar's liquidity reorder, dirty closed windows are reconstructed **before** the active section and Level 2 representative refresh. This removes stale pair keys as well as drawings, so they cannot suppress or share the new owner's pairs. Revised closed windows finalize again after the current bar's pivot transitions. Unchanged frozen windows are preserved. Existing Type 1 scenarios keep their source snapshots and single-use keys even when their source lines are removed; the normal scenario-before-reorder processing order is preserved.

## Level 1: within-section liquidity

Level 1 considers pending, alive, and dead bullish pivots inside one BoS or iCHoCH section, sorted by actual pivot candle. It tests neighboring pivots from newest to oldest. A valid pair consumes both pivots; if the pair fails the preconditions, the newer pivot is skipped and the next neighboring pair is tested.

The newest open section is provisional: it is cleared and reconstructed on every completed candle. A closed section is finalized on the same completed bar after pivot transitions, then stays frozen while its boundaries remain unchanged. An iCHoCH whose following BoS is unresolved is rebuilt provisionally until that BoS resolves, then finalized on that same completed bar after pivot processing. A pair that disappears and reappears while its section is open retains its Level 1 ID.

### Level 1 line lifecycle

For a candidate pair, the line joins the older pivot low to the newer, higher pivot low. Its **liquidity level** is the older pivot low. Its required confirmation level is the greatest high from the older pivot candle through the newer pivot candle, inclusive.

From the newer pivot candle forward, the first decisive event determines the line:

1. A low at or below the older pivot low arrives first: remove the candidate line.
2. A high at or above the required sweep high arrives first: confirm the line.
3. Neither happens: keep the line provisional (dashed) and continue evaluating it.

If one candle hunts both levels, the line is invalidated. This applies to both Level 1 and Level 2. When the newer pivot itself holds the required sweep high, that high counts as reached on the newer pivot candle; a simultaneous low hunt invalidates the line.

An active structural section is rebuilt on every closed bar because a pivot can move, become invalid, or alter the newest-to-oldest pairing. Consequently, a provisional Level 1 line may disappear, appear, or be replaced before its section closes. Final reconstruction runs after pivot processing on the same completed bar that closes the section, including that candle's final pivot state. The resulting lines stay frozen while the section boundary is unchanged. A later structural origin that reaches back into the section shortens its range and reconstructs its output under the revised boundary.

## Level 2: cross-section representative liquidity

Level 2 selects exactly one representative from each section: the eligible bullish pivot with the earliest actual pivot candle. It then sorts those representatives by pivot candle and performs a newest-to-oldest greedy matching pass across representatives from different sections, searching older representatives for a valid partner.

Level 2 expresses relationships between structural sections, while Level 1 expresses local relationships inside one section. Level 2 is reordered before the current candle's pivot processing:

- Every representative identity addition, removal, or replacement clears and rematches the complete current Level 2 registry from all current representatives.
- A representative’s state, pivot candle, or price change also triggers a rematch; an unchanged representative does not.
- Full rematching applies to both forming and confirmed records and preserves global newest-to-oldest, non-overlapping greedy pairing. Reappearing keys retain their assigned Level 2 sequence IDs.

Removing a confirmed Level 2 line does not cancel a Type 1 scenario that it already opened. That scenario retains its source-line snapshot and remains pending until its normal rules confirm or reject it.

### Reordering cautions and side effects

Level 1 clears and rebuilds the newest active BoS/iCHoCH section on every completed bar, using the pivot registry available before that bar's pivot processing. Level 2 uses a complete rematch after any representative identity or state, candle, or price change because replacing one representative can cascade through older greedy partner choices.

A representative replacement removes the complete Level 2 registry and rematches using each section's current oldest eligible pivot; obsolete pairs cannot survive that pass.

Level 2 rematches before current-bar pivot processing. A representative changed by those later pivot transitions is refreshed in the next completed bar's Level 2 pass.

The newest open section rebuilds before Level 2 representative refresh, using the same pre-pivot registry. Closed-section finalization is the separate post-pivot pass described below.

The result is intentionally ordering-sensitive but not concurrent: scenarios first observe the previous line registry, reordering then changes the live registry, and current-bar pivot changes are processed last. A current-bar pivot confirmation, invalidation, move, or hunt therefore affects ordinary liquidity pairing on the next completed bar.

For a section that closes on the current structural bar, Level 1 finalization runs on that same completed bar, after pivot processing. A preceding iCHoCH remains provisional until its following potential BoS resolves, then finalizes on that resolution bar after pivot processing. The current candle's pivot transitions are therefore included before the section is sealed. If that changes its representative, the following Level 2 pass performs a full rematch. The finalized Level 1 registry is available to scenario processing on the next completed bar.

Removing a line deletes its visual line and ID label and removes its live association. It does not erase its key-to-sequence-ID mapping, so a later reappearing pair uses the same `L2 #id`. It also does not delete an already-pending Type 1 scenario. Conversely, a line added by reordering cannot open a Type 1 scenario until a later bar, because scenario opening occurs before reordering on the current bar.

## Bullish scenarios

**Disable Type 1 scenarios** defaults to on. Turn it off to create and evaluate Type 1 scenarios and show their labels and resolved regions. Liquidity matching and Type 2 zones are unaffected.

Every confirmed line can open one independent bullish scenario when price sweeps its stored older-pivot-low level. Pending/forming lines cannot open scenarios. Level 1 and Level 2 source keys are namespaced, so matching pivot pairs in the two levels can each open their own scenario without collision.

Scenario markers include the source line ID: Level 1 uses `BL1?`, `BL1✓`, and `BL1×`; Level 2 uses `BL2?`, `BL2✓`, and `BL2×`. Scenarios continue independently if a provisional Level 1 source line is later removed during revalidation.

Each confirmed or invalidated Type 1 scenario also draws a rectangular region from its liquidity-sweep candle to its resolution candle. The top and bottom enclose the highest high and lowest low over that full interval, including both endpoint candles. Confirmed regions use the confirmed scenario color; invalidated regions use the rejected scenario color, with translucent fills. These are native Pine boxes with horizontal top/bottom edges and vertical sides, so they remain rectangular. A connector joins the source liquidity line’s first pivot to the left edge of each resolved rectangle. It uses the saved source pivot even if the liquidity line is later removed, and is removed when its rectangle is evicted. Pending scenarios have no region. **Show resolved Type 1 regions** controls these boxes and connectors independently of scenario markers. The newest 500 resolved regions are retained; each freezes at resolution and survives removal of its source liquidity line.

### Scenario algorithm

A scenario is created once per confirmed source-line key, on the first closed candle whose low sweeps the source line's stored liquidity level. The source line supplies an immutable snapshot to the scenario: its namespaced key, Level 1/Level 2 identity, line ID, liquidity level, and sweep bar. The initial marker is `BL1?` or `BL2?`.

While pending, a scenario waits for a new bearish-pivot candidate:

```text
source-level sweep → first new bearish-pivot candidate → bearish-pivot resolution
```

- `sequenceLow` is updated as before: tracking starts on a red candle (including a red source-sweep candle), then includes consecutive red candles and the following green candles. Dojis reset this unfinished low-tracking sequence.
- The first bearish-pivot candidate created after the source-sweep bar is linked to the scenario, without requiring a separate red run followed by a green run for that scenario. The detector creates the candidate on a red candle after green candles. If that red candle has already swept below the tracked `sequenceLow`, the scenario is rejected immediately. If no low is tracked yet, that red candle initializes `sequenceLow`.
- The linked bearish-pivot lifecycle then resolves the scenario. A high break that invalidates the bearish candidate confirms the scenario (`BL1✓`/`BL2✓`); a low break that confirms the bearish candidate rejects the scenario (`BL1×`/`BL2×`), as does a lower-low failure while the candidate remains pending. A simultaneous candidate-high break and scenario-low sweep confirms on green candles and rejects on red/doji candles. Independently, while no candidate is awaiting resolution, a previously eligible bearish pivot above the source liquidity level can confirm the scenario when its high is hunted.

Type 1 scenario creation and evaluation run before current-bar liquidity reordering and pivot transitions. It therefore reads the prior confirmed-line and alive-pivot registries. A current-bar pivot change affects Type 1 eligibility on the next completed bar; a pending scenario opened from a line later removed by that bar's reorder remains independent.

Doji candles do not unlink a candidate already awaiting resolution. Multiple scenarios may share the same bearish-pivot candidate; each keeps its own state, marker, and source identity.

### Why an already-open scenario survives Level 1 revalidation

Only a **confirmed** Level 1 line can open a scenario. However, that line can belong to the newest open structural section, whose Level 1 output is rebuilt on every closed bar. A subsequent rebuild may remove the line because a pivot moved or was invalidated, or pairing changed.

Removing that visual/source-line record does not cancel a scenario that was already opened from it. The scenario is stored separately and never re-reads the Level 1 line registry to decide whether it remains valid. It continues using the snapshot captured at its opening—especially the stored liquidity level and source key—until it confirms or rejects. This preserves the fact that the line was valid and swept at the time the scenario began, while allowing the live open section to show its current revalidated liquidity structure.

The source key is also recorded as already used. Therefore a line with that same key cannot open a second scenario if it later reappears during a rebuild; the original scenario remains the sole lifecycle for that source key.

## Inputs

The script has separate **Level 1 liquidity lines** and **Level 2 liquidity lines** input groups. Each level independently controls visibility, width, confirmed color, pending/forming color, and ID-label color. Shared pivot, BoS/CHoCH, scenario, and debug inputs affect both levels.

## Level 1 ownership diagnostics

**Debug → Show Level 1 ownership diagnostics** is enabled by default for screenshot diagnosis in both liquidity overlays. It adds a panel at the top left, line callouts, and labels on the endpoint candles. It does not change pairing or scenario decisions.

- A line callout such as `L1 #44 confirmed | S376` followed by `P484 -> P485` identifies the line, owning section, and older/newer candidate IDs. Forming lines use `L1 ? forming` until they receive a confirmed-line ID.
- Candle labels use `P484@2121`: candidate ID 484 at candle index 2121, using the endpoint stored in the line snapshot. These are not line IDs.
- The panel records symbol, timeframe, current candle index, and touch policy. Each row includes section type (`BoS`, `potential BoS`, or `iCHoCH`), lifecycle state (`active`, `provisional`, or `frozen`), inclusive region bounds, and both endpoint IDs/indices. An active region ends at the current candle.
- **Same S reuse** counts distinct `(section ID, pivot ID)` combinations appearing more than once across retained Level 1 confirmed and forming lines. **Cross S reuse** counts distinct pivot IDs used by more than one section. Both starting and ending roles are counted together. These counts cover the full retained Level 1 registry, even when only some rows are displayed; a pivot can contribute to both counts. Level 2 lines are excluded.
- **Recent Level 1 lines to annotate** defaults to 12, ordered by the newer endpoint candle. Increase it up to 40 for a wider screenshot. Older lines retain their ordinary line-ID labels.
- To investigate an older pictured line, enter its numeric ID in **Focus confirmed Level 1 line ID (0 = recent)**. The focused line comes first, followed by lines sharing either endpoint. A missing ID is reported explicitly. Set this input back to 0 for recent lines.

For the next screenshot, include the diagnostic panel, the suspect lines, and their endpoint labels. If the panel covers those candles, pan/zoom the chart to leave room. Section/candidate IDs and candle indices are local to the loaded history and settings, so capture these together in one run. The indicator still shares Vela's total 500-label rendering limit; diagnostics use a bounded snapshot of callouts and can displace older labels. Turn the diagnostic toggle off to return to the ordinary display.

## Limits

Detection, pairing, and scenario transitions run only on confirmed bars. Open iCHoCH marker endpoints also follow the live candle. Dynamic historical OHLC reads are limited to Pine's 5,000-bar window; pairs with inaccessible required values do not match. TradingView's declared 500 line/label object limits may prevent all historical output from being displayed on dense charts. This indicator is descriptive and is not a trading recommendation.
