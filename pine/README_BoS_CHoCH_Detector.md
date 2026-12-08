# BoS / CHoCH Detector

The purple iCHoCH line spans its region: while open it reaches the current candle, including the live candle; after closure it stays fixed at the region endpoint. Structural detection still advances only on completed candles. This applies to the standalone detector and both bullish/bearish combined pivot/structure detectors.

[`BoS_CHoCH_Detector.pine`](BoS_CHoCH_Detector.pine) is the standalone,
pivot-free version of the repository's bidirectional market-structure engine.
It draws confirmed bullish and bearish BoS lines, their initial CHoCH markers,
and active independent-CHoCH (iCHoCH) ranges. It has no pivot, liquidity-line,
Type 1, or Type 2 scenario logic.

## Structure rules

The detector runs only on completed bars and begins with a direction inferred
from `Initial direction window`. It then follows this state machine:

1. `WAIT_PULLBACK` waits for an opposite-colour candle.
2. `FORMING` selects an up-structure highest high or down-structure lowest
   low. Further opposite-colour candles may improve that level and move its
   origin candle.
3. The first direction-resumption candle freezes the level and enters
   `AWAIT_HUNT`.
4. A wick hunt confirms the BoS: high at/above the level for up structure, or
   low at/below it for down structure.

The BoS line starts on the selected level-origin candle and ends on the hunt
candle. The confirmation/reversal candle remains the anchor for the next
structure scan. If the first pullback candle is excluded from scanning, that
retained anchor supplies the fallback level rather than being skipped.

## CHoCH and iCHoCH

For a confirmed up BoS, the initial CHoCH is the lowest low from the BoS
level-origin through the bar before the hunt. For a confirmed down BoS, it is
the highest high over the same range. The hunt candle is excluded.

Only the newest confirmed BoS owns an active CHoCH track. A counter-direction
wick that hunts it reverses the structure and creates an iCHoCH. An iCHoCH
uses the counter-trend extreme before its reversal candle, extends while it is
active, and closes immediately before the next iCHoCH or potential-BoS origin. While that BoS forms, the endpoint follows any change to its level-origin.

## Inputs and limits

- `Minimum swing percent` rejects a BoS whose level-to-initial-CHoCH swing is
  below the configured percentage.
- `Include first pullback candle in BoS level scan` controls whether the
  trigger pullback participates in initial level selection.
- Visual inputs control BoS, CHoCH, and iCHoCH colours and widths.
- The script declares TradingView's 500-line limit. Dense histories can cause
  older drawings to disappear while logical structure state remains available.

The Data Window can show current direction, structure phase, last BoS level,
last CHoCH level, and confirmed-BoS count.
