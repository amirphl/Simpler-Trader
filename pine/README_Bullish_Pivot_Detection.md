# Bullish Pivot Detection

[`Bullish_Pivot_Detection.pine`](Bullish_Pivot_Detection.pine) is a TradingView Pine Script v6 overlay that identifies bullish pivot lows, confirms them when their required high is hunted, and marks them as hunted when price later reaches their low.

The script runs only on confirmed bars. It keeps only live candidates in memory, so terminal pivots do not increase processing cost as chart history grows.

## Bearish mirror

[`Bearish_Pivot_Detection.pine`](Bearish_Pivot_Detection.pine) is the exact
directional mirror of this standalone detector. It creates a candidate from a
green run followed by a red trigger, tracks a moving maximum high, confirms
when the required low is hunted, and later marks the confirmed pivot dead when
its high is hunted. Its markers are a red downward triangle while alive and a
lime `×` when hunted. The inputs, closed-bar timing, hunt-equality setting,
and 500-marker retention policy are otherwise the same.

## What appears on the chart

- A green upward triangle (`▲`) marks a confirmed, still-alive bullish pivot.
- A red `×` replaces that triangle when a later candle hunts the confirmed pivot low.
- Pending and invalidated candidates have no chart marker.

The symbols are positioned `Icon offset ticks` below the pivot low. The script can retain at most 500 markers, matching its `max_labels_count` declaration.

## Definitions

| Term | Meaning |
| --- | --- |
| Green candle | `close > open`. |
| Red candle | `close < open`. |
| Doji | `close == open`; it is neither green nor red. |
| Hunt | A price comparison that reaches or breaks a level. Equality is included only when `Touch counts as hunt` is enabled. |
| Red run | One or more consecutive red candles tracked by the sequence state. |
| Preceding green run | Consecutive green candles immediately before a red run. |

## Candidate creation

A potential bullish pivot is created on a **green candle that follows at least one red candle**. The candidate is created after existing pivots have been updated for that bar.

For the new candidate:

| Field | Rule |
| --- | --- |
| Initial pivot low (`minLow`) | The lower of the red run's lowest low and the triggering green candle's low. |
| Initial pivot candle (`minLowBar`) | The candle where that selected low occurred. If equal, the red-run low remains selected. |
| Confirmation high (`maxHigh`) | The highest high of the red run, combined with the maximum of the immediately preceding green run when one exists. |
| Initial state | `PENDING`, in the `WAIT_NEXT` phase. |

The triggering green candle can confirm its own newly created candidate immediately if its high hunts `maxHigh`.

## Candidate lifecycle

```text
Red run + green trigger
          │
          ▼
       PENDING ── high hunted ──► ALIVE ── later low hunted ──► DEAD
          │
          └── invalidation low hunted before confirmation ──► INVALID
```

`DEAD` and `INVALID` records are immediately removed from their live arrays. Their names describe terminal outcomes; they are not retained as stored pivot records.

### 1. Pending state and moving low

Beginning on the bar after creation, every pending candidate is evaluated. If a candle makes a strictly lower low than the candidate's current `runningMin`, the script moves the candidate's running pivot level and pivot candle to that new low. Equal lows do not move it.

The candidate then follows one of three internal phases:

| Phase | Behavior |
| --- | --- |
| `WAIT_NEXT` | The first subsequent green candle starts `GREEN_RUN`; if its high hunts the confirmation high, the candidate confirms immediately. A red candle enters `NORMAL` and immediately confirms on a high hunt or invalidates on a low hunt; if both occur, invalidation wins. A doji keeps it in `WAIT_NEXT`. |
| `GREEN_RUN` | Further green candles can confirm when their high hunts the confirmation high, unless the same candle also hunts the invalidation low. A red candle enters `NORMAL` and immediately confirms on a high hunt or invalidates on a low hunt; if both occur, invalidation wins. A doji leaves the phase unchanged. |
| `NORMAL` | Every later candle checks both the confirmation high and invalidation low. This phase does not depend on candle color. |

### 2. Confirmation

A pending candidate confirms when its high condition wins. The script then:

1. Copies `runningMin` and `runningMinBar` to the final `pivotLow` and `pivotBar`.
2. Records the current `bar_index` as `confirmedBar`.
3. Removes it from pending records and places it in alive records.
4. Draws a green triangle if a marker slot is available. This standalone detector has no setting to disable pivot markers.

### 3. Invalidation before confirmation

Once a candidate is in `NORMAL`, hunting its original `minLow` invalidates it. It is removed without drawing a marker.

When one candle hunts both the confirmation high and invalidation low, the
bullish candidate is invalidated regardless of candle colour. Bearish candidates use the same both-level invalidation rule.

### 4. Hunting an alive pivot

Before pending candidates are processed on every confirmed bar, the script checks all alive pivots. A pivot is hunted only on a bar **after** its confirmation bar (`bar_index > confirmedBar`) whose low hunts `pivotLow`; candle color is irrelevant.

The alive record is then removed. If it has a marker, the marker becomes a red `×` and moves from the live-marker list to the retired-marker list.

## Hunt comparison setting

| `Touch counts as hunt` | High condition | Low condition |
| --- | --- | --- |
| Disabled (default) | `high > level` | `low < level` |
| Enabled | `high >= level` | `low <= level` |

The same setting affects pending-pivot confirmation, pending-pivot invalidation, immediate trigger-green confirmation, and the later hunt of an alive pivot.

## Bar-processing order

For every confirmed bar, the processing sequence is important:

1. Hunt and remove older alive pivots.
2. Update, confirm, or invalidate already-pending candidates.
3. If the current candle is green after a red run, create a new candidate and check for immediate confirmation.
4. Update the red/green sequence tracker for use on later bars.

This means a newly created candidate is not processed as an existing pending candidate until the next bar, except for its explicit immediate-confirmation check.

## Red/green sequence tracker

The script maintains `redCount`, `redMin`, `redMinBar`, `redMax`, and `precedingGreenMax`.

- A red candle starts or extends the red run. It updates the run's lowest low and highest high.
- On the first red candle of a run, its maximum is combined with the maximum high of the preceding uninterrupted green run; the stored preceding-green maximum is then cleared.
- A green candle resets the red-run values and builds `precedingGreenMax` for a possible following red run.
- A doji resets both the red run and the preceding-green maximum. Thus, it breaks either sequence.

## Marker retention and limits

The detector separates marker handles into live and retired groups:

- Live markers belong to still-alive pivots and cannot be removed, because they may need to turn into an `×`.
- Retired markers belong to already hunted pivots and may be removed to free label capacity.
- Before drawing a new alive-pivot marker, the script deletes the oldest retired markers until fewer than 500 retained markers remain.
- If all 500 retained markers are live, a newly confirmed pivot remains alive but receives no marker until capacity becomes available.

This marker limit affects only visualization, not pivot detection.

## Inputs

| Input | Effect |
| --- | --- |
| `Touch counts as hunt` | Determines whether equality counts as a high or low hunt. |
| `Alive pivot color` | Color of a confirmed-pivot triangle. |
| `Dead pivot color` | Color of the `×` after an alive pivot is hunted. |
| `Icon offset ticks` | Vertical distance between the pivot low and its marker. |
| `Icon size` | Marker size: Small, Normal, Large, or Huge. |
| `Debug` | Shows internal values in TradingView's Data Window. |

## Debug values

With `Debug` enabled, the Data Window shows:

- current red-sequence length;
- alive-pivot count;
- pending-pivot count;
- total live-pivot count (pending plus alive);
- retained-marker count (live plus retired).

## Practical notes

- The indicator identifies pivots using its explicit red/green sequence and hunt rules; it is not a generic fractal or swing-low algorithm.
- A marker appears only after confirmation, but its x-position is the actual pivot candle, which can be earlier than the confirmation candle.
- The script is not a trading strategy or recommendation. A confirmed pivot can be hunted later, and a historical `×` records that outcome.
