# Bullish Pivot Plus BoS/CHoCH Detector

The purple iCHoCH line spans its region: while open it reaches the current candle, including the live candle; after closure it stays fixed at the region endpoint. Structural detection still advances only on completed candles. This applies to the standalone detector and both bullish/bearish combined pivot/structure detectors.

[`Bullish_Pivot_Plus_BoS_CHoCH_Detector.pine`](Bullish_Pivot_Plus_BoS_CHoCH_Detector.pine) is a TradingView Pine Script v6 overlay with two independent components:

1. A **bidirectional market-structure detector** that draws bullish and bearish breaks of structure (BoS), their initial CHoCH markers, and independent CHoCH (iCHoCH) ranges.
2. A **bullish-pivot detector** that creates, confirms, invalidates, and hunts bullish low-pivot candidates.

The two components share the same chart and run on confirmed bars, but the pivot component does not change BoS/CHoCH decisions. It is an additional view of bullish pivot state alongside structural context.

`Bearish_Pivot_Plus_BoS_CHoCH_Detector.pine` uses the same bidirectional
BoS/CHoCH/iCHoCH engine. Its embedded pivot subsystem is the bearish mirror:
it detects pivot highs instead of pivot lows.

## Chart output

| Visual | Meaning |
| --- | --- |
| Lime / red BoS line | Confirmed bullish / bearish BoS, respectively. The line joins the BoS level-origin candle to the hunt candle. |
| Yellow / blue CHoCH marker | Initial bearish / bullish CHoCH associated with a confirmed BoS. |
| Purple iCHoCH line | An independent CHoCH range. It begins on its structural candle and extends until the following structural boundary. |
| Lime `▲` | Confirmed, still-alive bullish pivot. It is drawn below the actual pivot low. |
| Red `×` | A previously confirmed bullish pivot whose low was later hunted. |

## Common definitions

- A **green** candle has `close > open`; a **red** candle has `close < open`; a doji has equal open and close.
- A **structure hunt** uses wicks: high at/above an up-structure level or low
  at/below a down-structure level. Pivot hunts use `Touch counts as hunt` to
  determine whether equality counts.
- A direction is either `DIR_UP` or `DIR_DOWN`. Structure rules are symmetric across the two directions.

## Initial direction

After at least `Initial direction window` bars, the script adds each candle's direction: green is `+1`, red is `-1`, and a doji is `0`.

- A positive score starts an up direction.
- A negative score starts a down direction.
- On a tie, it scans from the oldest candle in the initialization window to find the first non-doji candle; its direction breaks the tie. If every candle is a doji, the initial direction remains up.

The initial structural anchor is the earliest bar of that effective initialization window.

## BoS and CHoCH structure logic

### Structure state machine

The detector uses three phases:

| Phase | Behavior |
| --- | --- |
| `WAIT_PULLBACK` | Waits for a candle opposite to the current direction. |
| `FORMING` | Finds and tracks a potential BoS level while counter-direction candles continue. |
| `AWAIT_HUNT` | After a direction-resumption candle, waits for price to hunt the potential BoS level. |

### Creating a potential BoS

In `WAIT_PULLBACK`, an opposite-color candle begins a pullback.

- In an up direction, the potential BoS level is the **highest high** from the current anchor through the pullback scan range.
- In a down direction, it is the **lowest low** over that range.

`Include first pullback candle in BOS level scan` determines whether the trigger pullback candle participates. If excluding it leaves no candle after the retained structural anchor, that anchor is the seed. The anchor candle therefore remains eligible for the next BoS scan, including after a confirmation or reversal.

The detector stores this as a potential BoS immediately. If later opposite-color candles establish a better level, the level and its origin candle move: higher high in an up direction, lower low in a down direction.

### Confirming a BoS

When a direction-resumption candle appears, the state changes to `AWAIT_HUNT`. A BoS confirms when price hunts the forming level:

| Direction | BoS level | Hunt test |
| --- | --- | --- |
| Up | Highest high | High/wick is at or above the level. |
| Down | Lowest low | Low/wick is at or below the level. |

Before confirmation, the script calculates the initial CHoCH as the counter-trend extreme from the BoS level-origin candle through the candle **before** the BoS hunt candle:

- Up structure: lowest low in the range, creating a bearish CHoCH level.
- Down structure: highest high in the range, creating a bullish CHoCH level.

The hunt candle is deliberately excluded from the initial CHoCH range. `Minimum swing percent`, when nonzero, rejects a BoS if `abs(BoS level − CHoCH level) / midpoint × 100` is below the configured threshold. A rejected setup is reset rather than promoted to a confirmed BoS.

### Active BoS CHoCH cascade and reversals

Confirming a newer BoS retires the prior active BoS CHoCH track and creates the replacement track. On an opposite-direction candle, the script checks that single current confirmed track:

- In up structure, a CHoCH is hunted if the low wick is at or below the track level.
- In down structure, it is hunted if the high wick is at or above the track level.

For a hunted track, its live level is updated to the current counter-trend wick. If that active BoS track is hunted, the detector reverses structure, retires the track, and creates an iCHoCH for the new direction. Per-BoS cascade markers are intentionally not drawn, avoiding a duplicate marker beside the terminal iCHoCH.

## Independent CHoCH (iCHoCH) lifecycle

An iCHoCH is created whenever the active BoS CHoCH triggers a reversal, or when an existing iCHoCH is itself hunted by an opposite-direction move.

Its structural level is the counter-trend extreme within the preceding valid range, excluding the hunt candle that caused the reversal:

- New up direction: lowest low.
- New down direction: highest high.

The purple iCHoCH line starts at that structural candle. While it is active, its right endpoint reaches the current candle, including the live candle. It closes at the candle immediately before the next iCHoCH or potential-BoS structural start. If adjacent starts leave it with an empty range, the line is deleted.

When an iCHoCH is followed by a potential BoS, its endpoint remains linked to the moving BoS level-origin. If the forming BoS discovers a better level, the endpoint is adjusted to remain one bar before that new origin.

## Bullish pivot detector

The embedded pivot detector is the bullish version: it finds potential lows after a red run followed by a green candle. It has no bearing on structural direction; it can identify bullish pivots while the BoS/CHoCH state is up or down.

### Candidate construction

On a green candle after one or more red candles, the script creates a pending candidate:

| Value | Construction |
| --- | --- |
| Initial low (`minLow`) | Lower of the red-run low and the trigger-green low. |
| Initial pivot candle | Candle containing that selected low; an equal low keeps the red-run candle. |
| Confirmation high (`maxHigh`) | Maximum high of the red run, including the preceding uninterrupted green run where present. |

The trigger-green candle may confirm the candidate immediately if its high hunts `maxHigh`.

### Pending phases

On later confirmed bars, a pending candidate moves to a strictly lower running low whenever one is made. It then follows these phases:

| Phase | Behavior |
| --- | --- |
| `WAIT_NEXT` | A green candle begins `GREEN_RUN` and can confirm on a high hunt; a red candle enters `NORMAL` and immediately confirms on a high hunt or invalidates on a low hunt (invalidation wins if both occur); a doji changes nothing. |
| `GREEN_RUN` | Further green candles can confirm on a high hunt unless they also hunt the invalidation low; a red candle enters `NORMAL` and immediately confirms on a high hunt or invalidates on a low hunt (invalidation wins if both occur); a doji changes nothing. |
| `NORMAL` | Every candle checks confirmation high and invalidation low regardless of color. |

In `NORMAL`, a high hunt confirms and a low hunt invalidates. If both occur on
one candle, the bullish-pivot detector invalidates the candidate regardless of candle colour. The bearish companion also invalidates a candidate when both levels are swept.

### Confirmed and hunted pivots

On confirmation, the running low becomes the final pivot low/candle and a lime upward marker is drawn. A pivot is checked for hunting only on later bars; when a later bar hunts its final pivot low, the marker becomes a red `×` and the pivot becomes dead.

The script retains only pending and alive pivots. It preserves live markers and reclaims older hunted-pivot markers when marker slots are needed.

## Processing order

On each confirmed bar, the structure detector runs first. Open iCHoCH marker endpoints also follow the live candle as a visual update. The bullish-pivot detector then runs in this order:

1. Hunt and remove previously alive pivots.
2. Update, confirm, or invalidate pending candidates.
3. Create a candidate when the current green candle follows a red run, including its immediate-confirmation check.
4. Update red/green sequence state for future candidate creation.

Therefore, a candidate created on the current bar is not processed as an existing pending candidate until the next bar, apart from explicit immediate confirmation.

## Inputs

| Group | Inputs | Effect |
| --- | --- | --- |
| Structure | Initial direction window, minimum swing, pullback scan inclusion | Controls direction inference and BoS/CHoCH state transitions. |
| Structure visuals | BoS/CHoCH colors, marker size/offset/width | Controls line and marker appearance. |
| Pivot detection | Hunt equality, alive/dead colors, pivot marker offset/size | Controls bullish-pivot confirmation, invalidation, hunting, and symbols. |
| Debug | `Show debug values in Data Window` | Enables diagnostics for structure and pivot state. |

## Debug values

The Data Window can show current direction, most recent BoS and CHoCH level/index values, active BoS count, structure phase, red-sequence length, alive-pivot count, and pending-pivot count.

## Important limits

- All decisions occur on confirmed bars; intrabar movements are not final.
- The script declares a maximum of 500 lines and 500 labels. Dense histories can reach TradingView drawing limits.
- Bullish pivots are a separate, rule-based detector; they are not generic fractal lows, trade signals, or guarantees of reversal.
- BoS and CHoCH terminology is bidirectional in this indicator; only the embedded pivot subsystem is bullish-specific.
