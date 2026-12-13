# Type 2 Bullish Scenarios

`Bullish_Scenarios_T2.pine` is a TradingView Pine Script v6 overlay. It implements one Type 2 bullish-zone state machine. The former Type 3 pivot-origin source feeds that same Type 2 state machine; there is no separate Type 3 confirmation sequence or visual treatment.

Pivot IDs remain stored because liquidity lines and scenarios reference them. When pivot markers are enabled, hunted markers are reclaimed before allocating new ones; pivot markers, liquidity IDs, scenario markers, and (where applicable) zone markers have category retention caps of 500. These caps share the indicator's total 500-label rendering limit; they do not add together. On dense charts the renderer may remove older labels while their logical records remain.

The overlay retains the existing bidirectional market-structure engine, bullish and bearish pivot detectors, Level 1 and Level 2 bullish liquidity lines, and Type 1 liquidity-line scenarios. Type 2 adds independent bullish zones without changing those source systems' own state transitions.

All decisions are made on completed bars. This indicator is descriptive tooling only and is not a trading recommendation.

## Terminology

| Term | Meaning |
| --- | --- |
| Source candle | The historical candle from which a bullish zone is created. Its candle index is the zone's immutable identity. |
| Upper boundary | The source candle's full-wick high. |
| Lower boundary | The source candle's full-wick low. |
| Return from above | Price reaches or crosses the upper boundary after being established above the bullish zone. |
| Alive liquidity line | A current pending/forming or confirmed Level 1 or Level 2 bullish liquidity-line record. |
| Pending bearish pivot | A bearish-pivot candidate that is still live and whose source high may continue to move. |
| Confirmed alive bearish pivot | A confirmed bearish pivot that has not yet been hunted and removed. |
| BoS level-origin candle | The candle whose high (up BoS) or low (down BoS) determines the BoS level and from which the BoS line is drawn. |

`Touch counts as hunt` controls whether equality counts for upper-boundary entry, bearish-pivot hunts, and lower-boundary sweeps. The above-zone gate is always strict: price must trade **above**, not merely touch, the upper boundary.

## Type 2 source selection

Type 2 bullish zones can be selected from four independent source routes:

1. A confirmed upward CHoCH.
2. A confirmed upward independent CHoCH (iCHoCH).
3. A downward BoS when it first enters `AWAIT_HUNT`.
4. A confirmed, alive bullish pivot whose pivot candle precedes the level-origin candle of the current upward or downward BoS in `AWAIT_HUNT`.

For route 4, the bullish pivot must not participate in a pending/forming or confirmed bullish liquidity line at the time of selection. This is the former Type 3 source route, now treated exactly like every other Type 2 source after selection.

The source candle always supplies the full wick-to-wick zone range. There is no body-only variant and no later adjustment of either boundary.

### Down-BoS route timing

A Down-BoS Type 2 source is selected when a **down-structure potential BoS**
first enters `AWAIT_HUNT`; it is not necessary for that BoS to have completed
its later low-wick hunt. During `FORMING`, the level-origin is the lowest low
and may move only while counter-direction (green) candles continue. The first
direction-resumption (red) candle freezes that origin and opens the Type 2
source route. The origin candle itself need not be red: it can be the retained
structural anchor or any green candle that supplied the selected low.

The origin candle supplies the zone's full high-to-low range. On the red
selection candle, a same-bar entry is valid only when price traded strictly
above the origin high and returned through that high (including a touch only when touch-counting is enabled) without reaching the
origin low. A low at or below the origin low invalidates the zone instead.

### Classification at selection

Every new source is classified once:

- `T2-L` — its source candle participates in at least one pending/forming or confirmed Level 1 or Level 2 bullish liquidity line.
- `T2-OB` — it has no such association and is treated as an order-block source.

Classification is a historical label, not a live eligibility switch. A later liquidity-line rebuild, confirmation, removal, or invalidation does not relabel the zone. Current line membership is consulted only for the additional Type 2 target described below.

## Identity, duplicate selection, and creation-time validity

The source candle index is the canonical bullish-zone key. If another structural route selects a candle that already has a zone, the overlay reuses the record, increments `selectionCount`, and preserves the original classification, boundaries, and state. `selectionCount` begins at `1` when the record is first created.

This prevents duplicate zones where, for example, a Down-BoS source later becomes an upward iCHoCH source. A confirmed zone rearms under the same identity; invalidation permanently ends its use. An inactive pivot-origin zone that has never confirmed may be retired by post-reorder reconciliation, releasing its source key for a later fresh `T2-OB` zone.

Before a newly selected source becomes actionable, the overlay scans every completed candle after the source candle through the selection candle, inclusive. The source candle itself is excluded because its low defines the lower boundary. If any scanned candle sweeps the lower boundary, the record is created directly in `INVALIDATED` state; no pending box or label is drawn.

Historical OHLC access is safely bounded by Pine's 5,000-bar dynamic history limit. If a required historical value is inaccessible, the related overlap/selection calculation declines to match rather than causing a runtime error.

## Zone state machine

Each bullish zone owns its state independently of every other zone, liquidity line, pivot, and scenario.

| State | Meaning |
| --- | --- |
| `WAIT_ABOVE` | Price has not yet traded strictly above the zone's upper boundary. Only Down-BoS and pivot-origin zones can begin here. |
| `WAIT_ENTRY` | Price is established above the zone and the overlay waits for a return through the upper boundary. |
| `WAIT_PIVOT` | Entry has occurred. The zone evaluates the Type 2 bearish-pivot targets on every completed bar. |
| Confirmation | A permitted target was hunted without a lower-boundary sweep. The zone rearms in `WAIT_ABOVE` for a later bar. |
| `INVALIDATED` | The lower boundary was swept while the zone was pending. Terminal. |

There is no first-green-candle state. A qualifying entry moves directly to `WAIT_PIVOT`, and the entry bar itself is evaluated.

### Entry rules by source route

**Up CHoCH and Up iCHoCH sources** begin in `WAIT_ENTRY`: their structural confirmation has already established the intended above-zone context, so they wait for a subsequent return through the upper boundary.

**Down-BoS and pivot-origin sources** may be selected while price is inside or below the historical source range. If price has not traded strictly above the upper boundary on the selection bar, they begin in `WAIT_ABOVE`. Once price trades above, they move to `WAIT_ENTRY` unless that same completed bar also returns through the upper boundary. A bar that trades above the upper boundary and whose low hunts that boundary is a valid entry bar and is evaluated immediately.

After each confirmation, a subsequent bar must trade strictly above the upper boundary and return through it before another confirmation. Both can occur on the same subsequent bar. The lower-boundary sweep permanently invalidates the zone.

## Type 2 confirmation targets

While a zone is in `WAIT_PIVOT`, the overlay recalculates targets on every completed bar. It compares **pivot source-candle indices**, never candidate-creation bars or confirmation bars.

Before target selection, exclude every pending or confirmed bearish pivot whose source candle is a **confirmed BoS level-origin candle**. A pivot on the candle that establishes an up-BoS higher high or a down-BoS lower low is not a Type 2 target, even if it is otherwise pending, confirmed, alive, or newest. Target selection continues through the remaining eligible pivots.

1. Find the remaining pending, alive bearish pivot with the greatest source-candle index. This is the **reference pivot**.
2. Find the remaining confirmed, alive bearish pivot with the greatest source-candle index strictly before the reference pivot. This is the **primary target**.
3. Determine whether the reference pivot itself is an **additional target** from the source candle's current live liquidity membership.

The primary target is eligible for every Type 2 zone. The additional reference target follows this table:

| Current live liquidity association of the zone source | Primary target | Additional reference target |
| --- | --- | --- |
| Level 1 only | Eligible | Ineligible |
| Level 2, with or without Level 1 | Eligible | Eligible |
| No live bullish liquidity line | Eligible | Eligible |

The zone's `T2-L` or `T2-OB` label remains unchanged while this table is recalculated. Thus, a source initially labelled `T2-L` may later gain or lose the additional target as current line membership changes, without being recreated or reclassified.

If no pending reference pivot exists, neither target exists for that bar. If a reference pivot exists but no confirmed alive pivot precedes it, only the additional reference target can qualify—and only for a Level 2-associated or no-association source. Targets may lie inside or outside the bullish zone; there is no post-entry index cutoff.

## Confirmation and invalidation priority

Every pending-zone state (`WAIT_ABOVE`, `WAIT_ENTRY`, and `WAIT_PIVOT`) checks
the lower boundary on every completed candle after its source candle. A sweep
invalidates the zone immediately, before above-zone gating, entry, or target
evaluation. The source candle itself is excluded because its low defines the
boundary.

For a `WAIT_PIVOT` bar that was not invalidated, the script checks whether an
eligible target high was hunted.

| Eligible target hunted | Lower boundary swept | Result |
| --- | --- | --- |
| No | No | Continue evaluating |
| Yes | No | `CONFIRMED` |
| No | Yes | `INVALIDATED` |
| Yes | Yes | `INVALIDATED` |

The lower-boundary sweep has priority even if an eligible target is hunted on
the same candle. Hunting both eligible targets on the same candle is otherwise
one confirmation event. The zone rearms after that bar; an invalidated zone is never reopened.

## Relationship to Type 1, liquidity reordering, and pivot cleanup

**Disable Type 1 scenarios** defaults to on. Turn it off to create and evaluate Type 1 scenarios and show their labels and resolved regions. Liquidity matching and Type 2 zones are unaffected.

Type 1 and Type 2 are separate scenario records with independent labels and sources. They use the liquidity and pivot registries in a defined closed-bar pipeline.

Scenario creation and evaluation occur before the current candle reorders liquidity lines or mutates pivots. Type 1 therefore opens only from the confirmed-line registry that existed before this candle's reorder. Type 2 sources and existing zones likewise see the pre-reorder liquidity and pre-pivot registries. A newly opened Type 1 scenario does not advance on its sweep bar. A Down-BoS or pivot-origin Type 2 zone may, however, enter and evaluate on its selection bar when that bar both trades strictly above and returns through the upper boundary.

The subsequent liquidity reorder may remove a line that opened a Type 1 scenario. That pending Type 1 scenario retains its immutable source snapshot and continues normally. It is never cancelled, rebound, or relabelled by the reorder.

### Retrospective section ownership

A new structural section claims its suffix from its actual origin candle. Every older overlapping section is truncated, including frozen potential BoS sections that the new iCHoCH replaces. Empty sections keep their IDs but have no Level 1 output, Level 2 representative, or iCHoCH marker. During liquidity reordering, revised closed windows rebuild before the active section and Level 2 refresh, so obsolete pair keys cannot suppress replacement pairs. They finalize again after pivots on that same completed bar. Unchanged frozen windows stay intact. Existing Type 1 snapshots and Type 2 records remain governed by their normal independent lifecycle/reconciliation rules.

### Inactive pivot-origin Type 2 reconciliation

After Level 1 and Level 2 reordering, only pivot-origin zones in `WAIT_ABOVE` or `WAIT_ENTRY` that have never confirmed are reconciled:

- If the source pivot now participates in any live bullish liquidity line, the inactive zone is retired and its drawings are deleted.
- Retiring the inactive record releases its source identity. If that pivot later loses every live liquidity association while still eligible for the current `AWAIT_HUNT` BoS, it creates a fresh `T2-OB` zone with `selectionCount = 1`.
- `WAIT_PIVOT`, previously confirmed, and `INVALIDATED` zones are not reconciled away. They remain independent of later liquidity changes.

Only after scenario evaluation, liquidity reordering, and inactive-zone reconciliation does pivot processing run. Pivot confirmations, invalidations, moved pivot candles, and pivot hunts caused by the current candle affect ordinary scenario eligibility and liquidity matching beginning on the next completed bar. Linked Type 1 resolution and closed-section finalization consume the resulting pivot state on the current bar.

## Liquidity-line ambiguity and history limits

The retained Level 1/Level 2 engine defaults to removing a line when one candle reaches both its required sweep high and older-pivot low, because OHLC cannot establish which occurred first. The **Liquidity line arbitration** input can instead select the legacy candle-direction approximation. This affects live liquidity membership and therefore Type 2 source classification, reconciliation, and additional-target eligibility.

Dynamic OHLC reads are bounded to Pine's 5,000-bar history window. A new Type 2 zone is not created if its source high or low is unavailable; existing records retain their stored boundaries.

## Processing order

The high-level closed-bar order is:

```text
market structure
→ Type 1/Type 2 evaluation and creation using prior lines
→ revised closed-window / active Level 1 rebuilds → Level 2 reordering
→ inactive pivot-origin Type 2 reconciliation
→ bearish/bullish pivot transitions and hunts → linked Type 1 resolution
→ resolved Type 1 regions → same-bar closed-section Level 1 finalization
```

Structural Type 2 sources are queued by market structure and consumed during scenario creation, before liquidity reordering. Their initial classification uses the prior registry. Reconciliation corrects only never-confirmed inactive pivot-origin zones against the refreshed registry; other zones retain their identity and classification.

## Ordering effects, side effects, and cautions

Pine executes this overlay serially for each completed bar. There are no threads, locks, or simultaneous writes. What can appear to be a race is an **ordering effect**: one subsystem observes a registry before another subsystem changes it later on the same bar.

### Registry visibility by stage

| Consumer | Liquidity-line view | Pivot view | Same-bar consequence |
| --- | --- | --- | --- |
| Type 1 creation/evaluation | Prior, pre-reorder registry | Prior, pre-transition registry | A line or pivot changed by this candle is visible on the next bar. |
| Type 2 creation/evaluation | Prior, pre-reorder registry | Prior, pre-transition registry | Target eligibility and source classification use the prior view for this bar. |
| Level 1/Level 2 reorder | Rebuilds the current line registry | Prior, pre-transition registry | Current-candle pivot changes cannot alter this bar's rematch. |
| Inactive Type 2 reconciliation | Freshly rebuilt registry | Prior, pre-transition registry | Only never-confirmed `WAIT_ABOVE`/`WAIT_ENTRY` pivot-origin zones can be retired or recreated. |
| Pivot processing | Does not rerun ordinary scenarios or liquidity | Current-candle transition/hunt state | Linked Type 1 resolution and closed-section Level 1 finalization consume this state now; ordinary eligibility changes reach the next bar. |

### Level 2 reorder consequences

- Every Level 2 representative identity addition, removal, or replacement removes and rematches all current Level 2 records, including confirmed records. This is a membership update, not a retroactive cancellation of a scenario opened from one of those records.
- A representative’s state, pivot candle, or price change also triggers a rematch; an unchanged representative does not.
- A line key that reappears reuses its existing sequence number. It may receive a new drawing object and a new place in the per-bar label stack.
- A removed line is no longer a live liquidity association for future Type 2 reconciliation or target eligibility. A pending Type 1 scenario opened from it remains independent because it stores a source snapshot.

Full rematching is required because greedy matching consumes representatives from newest to oldest. Replacing one representative can alter an older representative's valid partner and cascade through nominally unaffected pairs. The full clear preserves global non-overlap and fresh-pass equivalence.

### Type 2 reconciliation boundaries

- Structural-source Type 2 zones are never retired merely because their source later gains or loses liquidity membership.
- Pivot-origin zones that already reached `WAIT_PIVOT` are pending and are protected from reconciliation, even if the source subsequently becomes part of a liquidity line.
- Retired records remain in the logical array for history/debugging but have no drawing and are excluded from active source-key ownership. This prevents array-index instability while permitting a later fresh record for the same source candle.
- Recreated zones do not inherit state, target IDs, labels, drawings, or `selectionCount` from a retired record.

### Practical cautions

- Do not interpret a same-bar line removal as proof that a pending Type 1 scenario was invalid: the scenario uses its captured liquidity level and source key until its own rules resolve it.
- Do not expect a pivot confirmed or hunted on a bar to create, remove, or retarget a Type 2 zone until the next completed bar. This one-bar latency is intentional and prevents pivots and liquidity reordering from observing partially updated state.
- A section that closes during market-structure processing finalizes on that same completed bar, after pivot processing. A preceding iCHoCH remains provisional while the following potential BoS is unresolved; it finalizes after pivots on that BoS's resolution bar. Closing/resolution-bar pivot transitions are included in the sealed Level 1 output. Any resulting representative change triggers a full rematch in the following bar's Level 2 pass.
- The visual registry is not the historical truth: drawings may be deleted by line rematching, zone invalidation/retirement, or TradingView object limits while the corresponding logical record remains stored.
- Historical replay and real-time closed-bar operation follow the same order. Intrabar movements are intentionally ignored; only the completed bar's OHLC values participate in the stage decisions.

## Drawings, colors, and object lifetime

All colors below are input defaults; the user can override every listed color
except the independent-CHoCH purple. A visibility switch controls whether its
feature allocates drawing objects during script execution; it does not alter
the feature's logical records or state transitions.

### Type 2 bullish-zone drawings

The **Type 2 bullish zones** group controls zone boxes and labels. A zone uses
the source candle's complete wick range: the box starts at `sourceBar`, its top
is the source high, and its bottom is the source low. While actionable, its
right edge advances to each evaluated completed bar.

| Zone lifecycle | Box | Label | Default colors |
| --- | --- | --- | --- |
| New / `WAIT_ABOVE` / `WAIT_ENTRY` / `WAIT_PIVOT` | Filled box from the source bar through the current evaluation bar | `T2-L?` or `T2-OB?`, initially placed at the source bar above the upper boundary | Orange fill at 85 transparency; orange border and label text |
| Confirmation | The box is recolored and continues to extend while rearmed | A `T2-L✓` or `T2-OB✓` label is retained at each confirmation bar | Lime fill at 85 transparency; lime border and label text |
| `INVALIDATED` | Deleted | Existing confirmation labels remain | No active zone box remains |
| `RETIRED` by inactive pivot-origin reconciliation | Deleted | Deleted | No retired-zone drawing remains |

The lower-boundary check has priority. Thus a bar that reaches a Type 2 target
and sweeps the lower boundary produces the `INVALIDATED` outcome and deletes
the zone drawing; it is not recolored as confirmed.

`T2-L` and `T2-OB` are classification labels, not color variants: both use the
same pending or confirmed palette. Zone labels have their own per-bar vertical
stack. A later label on the same bar is placed higher by a step derived from
the pivot icon-offset input, so it does not intentionally occupy the same
coordinate as an earlier Type 2 label.

### Type 1 scenario drawings

The **Bullish scenarios** group controls Type 1 labels and resolved regions. Both liquidity levels use the shared [Type 1 algorithm](README_Bullish_Scenario_Detection_Implementation.md): link the first new bearish candidate after the sweep, without a separate red/green prerequisite, while preserving sequence-low tracking and prior-pivot confirmation.

Each confirmed or invalidated Type 1 scenario draws a native rectangular box from its sweep candle to its resolution candle. Its top/bottom enclose the highest high and lowest low over that interval, including both endpoint candles. Confirmed regions use the confirmed scenario color and invalidated regions use the rejected scenario color, with translucent fills. Pending scenarios have no region; resolved regions freeze. **Show resolved Type 1 regions** controls these boxes independently of labels.

| Event | Text | Location | Default text color |
| --- | --- | --- | --- |
| Source liquidity level is swept | `BL1? #id` or `BL2? #id` | Sweep bar, below the stored liquidity level | Orange for Level 1; the Level 2 confirmed-line color (fuchsia) for Level 2 |
| Scenario confirms | `BL1✓ #id` or `BL2✓ #id` | Resolution bar, above the target pivot high | Lime |
| Scenario rejects | `BL1× #id` or `BL2× #id` | Resolution bar, below the recorded sequence low | Red |

The existing scenario label is moved and recolored on resolution; a second
scenario label is not created. Scenario labels use a separate per-bar stack
and therefore do not share the Type 2-label stack. If scenario visibility was
off when the scenario opened, no label object exists to update later, although
the scenario state machine still runs.

### Supporting overlay drawings

The same script also draws the source systems that Type 1 and Type 2 consume.
Their defaults are intentionally visually distinct:

| Feature | Drawing and default appearance |
| --- | --- |
| Bullish pivot | Visible by default (`Show pivot markers`), `▲` label at the pivot low minus 24 ticks; lime while alive, red `×` after it is hunted. |
| BoS | Solid horizontal line from level origin to hunt candle, width 4; bullish lime at 25 transparency and bearish red at 25 transparency. |
| CHoCH | Solid horizontal marker line, width 2; bearish CHoCH yellow and bullish CHoCH blue. Its vertical position is offset by 6 ticks. |
| Independent CHoCH | Dotted horizontal line, width 2, purple at 20 transparency; it reaches the current candle (including the live candle) while its section stays open, stops at the section endpoint when closed, and is deleted if the logical section is empty. |
| Level 1 liquidity | Diagonal pivot-low-to-pivot-low line. Confirmed records are aqua at 25 transparency, width 3, with an `L1 #id` midpoint label; forming records are dashed orange at 25 transparency. |
| Level 2 liquidity | Diagonal representative-pivot line. Confirmed records are fuchsia, width 1, with an `L2 #id` midpoint label; forming records are dashed yellow. Level 2 labels stack below their lines, while Level 1 labels stack above. |

The above colors and widths are all configurable in their respective input
groups except the independent-CHoCH color. The standalone chart indicator
order still determines z-order across separate Pine indicators; this script
only controls creation order within itself.

## Level 1 ownership diagnostics

**Debug → Show Level 1 ownership diagnostics** is enabled by default for screenshot diagnosis in both liquidity overlays. It adds a panel at the top left, line callouts, and labels on the endpoint candles. It does not change pairing or scenario decisions.

- A line callout such as `L1 #44 confirmed | S376` followed by `P484 -> P485` identifies the line, owning section, and older/newer candidate IDs. Forming lines use `L1 ? forming` until they receive a confirmed-line ID.
- Candle labels use `P484@2121`: candidate ID 484 at candle index 2121, using the endpoint stored in the line snapshot. These are not line IDs.
- The panel records symbol, timeframe, current candle index, and touch policy. Each row includes section type (`BoS`, `potential BoS`, or `iCHoCH`), lifecycle state (`active`, `provisional`, or `frozen`), inclusive region bounds, and both endpoint IDs/indices. An active region ends at the current candle.
- **Same S reuse** counts distinct `(section ID, pivot ID)` combinations appearing more than once across retained Level 1 confirmed and forming lines. **Cross S reuse** counts distinct pivot IDs used by more than one section. Both starting and ending roles are counted together. These counts cover the full retained Level 1 registry, even when only some rows are displayed; a pivot can contribute to both counts. Level 2 lines are excluded.
- **Recent Level 1 lines to annotate** defaults to 12, ordered by the newer endpoint candle. Increase it up to 40 for a wider screenshot. Older lines retain their ordinary line-ID labels.
- To investigate an older pictured line, enter its numeric ID in **Focus confirmed Level 1 line ID (0 = recent)**. The focused line comes first, followed by lines sharing either endpoint. A missing ID is reported explicitly. Set this input back to 0 for recent lines.

For the next screenshot, include the diagnostic panel, the suspect lines, and their endpoint labels. If the panel covers those candles, pan/zoom the chart to leave room. Section/candidate IDs and candle indices are local to the loaded history and settings, so capture these together in one run. The indicator still shares Vela's total 500-label rendering limit; diagnostics use a bounded snapshot of callouts and can displace older labels. Turn the diagnostic toggle off to return to the ordinary display.

### Object limits and removal

The indicator declares limits of 500 lines, 500 total labels, and 500 boxes, matching local Vela's supported property bounds. Logical records are retained separately from their drawings.

- Type 1 regions and Type 2 zone boxes share a 500-box FIFO budget. Creating a box evicts the oldest retained box when necessary. Type 2 eviction also removes that zone's active label. Logical scenario/zone state is unchanged, and an evicted Type 1 region is never recreated. Historical confirmation labels are subject to the zone-marker category limit.
- Zone invalidation and inactive pivot-origin retirement delete their active box
  and label immediately; historical confirmation labels remain.
- Level 1 open-section rebuilds and Level 2 rematching delete obsolete line
  objects and their line-ID labels. Pending Type 1 scenarios opened from a
  removed line retain their own label and snapshot.
- Pivot markers, liquidity IDs, Type 1 scenario markers, and Type 2 zone markers each have a category cap of 500, sharing a total rendering limit of 500 labels. Category caps are not additive reservations. Older labels may be removed while logical records remain. Lines and boxes have separate limits.
