# Pine Script Review

The reviewed scope is every `.pine` script in this directory, the local chart
page, and its Node.js tooling. `npm test` transpiles and executes every script
with PineTS and includes focused regression fixtures. PineTS is not a substitute
for TradingView Pine Editor compilation or TradingView replay validation.

## Resolved correctness issues

### Explicit ambiguous-candle liquidity policy

`f_formingLineOutcomeBetween` in `Bullish_Liquidity_Lines_v2.pine` and
`Bullish_Scenarios_T2.pine` cannot infer the intrabar order when one candle
reaches both the sweep high and older-pivot low. Both scripts now expose a
shared `When sweep high and older-pivot low occur on one candle` input.

The default `Remove line` policy is conservative and does not claim to know the
intrabar path. `Use candle direction` retains the legacy approximation:
bullish means low-first, bearish means high-first, and a doji removes the line.
This choice applies to Level 1 and Level 2.

### Globally greedy Level 2 rematching

Both rich overlays previously preserved nominally unaffected pairs when the
newest representative changed. Because matching is greedy from newest to
oldest, that could leave stale or overlapping pairs.

Representative refresh now reports actual identity changes. Every identity
change clears and rematches the complete current Level 2 registry, including
confirmed and forming records. Dirty sections whose representative identity is
unchanged do not trigger a rematch. Existing Type 1 scenarios retain their
immutable source snapshots.

### Closing-bar pivot transitions in sealed Level 1 sections

A section closed during market-structure processing is no longer sealed before
that candle's pivot pass. Final reconstruction is deferred until the next
completed bar, before structure and scenario evaluation. Closing-bar pivot
confirmation, invalidation, movement, and hunts can therefore participate in
the final Level 1 output. The refreshed representative triggers a full Level 2
rematch later in that bar if its identity changed.

### Swing-filter denominator and missing CHoCH levels

All five structure engines reject a missing CHoCH level before confirming a
BoS. When `Minimum swing percent` is enabled, they calculate the denominator
from the absolute midpoint of the BoS and CHoCH levels and reject a zero
midpoint. Negative-valued series therefore use the same relative-swing rule,
without accepting a setup merely because its signed midpoint was non-positive.

### Historical-access bounds

Dynamic OHLC reads in the standalone and combined structure engines are bounded
to Pine's 5,000-bar history window. The liquidity overlay now applies the same
guards, including candle-overlap checks; the Type 2 overlay already had most of
these guards. Range scans can adopt the first accessible candidate instead of
remaining stuck on an inaccessible initial value. Type 2 also declines to
create a new zone when its source boundaries are unavailable.

### Initial-direction tie consistency

The rich overlays now match the standalone and combined detectors: a tied
initial direction score is resolved by the oldest non-doji candle in the
initialization window, with up as the all-doji fallback.

### Local chart and review tooling

The chart selector includes every current Pine script. Indicator callbacks are
ignored after their indicator has been removed or replaced, preventing stale
async events from overwriting current status. `npm test` now runs the local
regression suite instead of the default failing placeholder.

## Remaining limitations

### Structure scans after more than 5,000 bars

All five structure engines can retain a structural anchor for more than 5,000
bars while waiting for the first opposite-colour candle. Their BoS level scan
then seeds its extreme from an inaccessible anchor. The seed is `na`, so later
comparisons do not recover a level; the forming BoS can become stuck. Clamping
the scan to available history would discard the true earlier extreme. A correct
fix needs an incrementally maintained extreme and origin, plus regression and
TradingView replay coverage for long sections.


### Open-section liquidity rebuild cost

The active Level 1 section is still cleared and rebuilt on every completed bar.
This is required by the current implementation because both pivot membership
and forming-line outcomes can change. Long sections with many pivots can be
expensive due to pivot scans, greedy pairing, range-extreme scans, and forming
line evaluation. A future optimization needs an invalidation/incremental model
that preserves those outcomes; the currently written change flags alone are not
sufficient.

### Drawing and registry retention

TradingView enforces the declared 500-object limits. Type 2 zone drawings have
an explicit visible-box trim, and standalone pivot scripts retain a bounded
marker set. Other BoS/CHoCH, liquidity-line, scenario, and confirmation labels
still rely on platform limits. The richer overlays also retain historical
records and identity maps without a lifecycle cap, so drawings can disappear
while logical records remain. Dense, long-history charts need stress testing.

### Same-candle pivot and scenario arbitration

Pivot and linked-scenario rules still use documented candle-colour heuristics
for some simultaneous high/low events. These are separate from the configurable
liquidity-line policy. OHLC data cannot prove true intrabar order; use
lower-timeframe analysis if that ordering must be known.

### Duplicated implementations

The standalone bullish/bearish structure overlays share near-identical market
structure code. `Bullish_Liquidity_Lines_v2.pine` and
`Bullish_Scenarios_T2.pine` also duplicate the richer structure/liquidity
engine. Behavioral changes must be propagated manually. The regression suite
checks all variants, but a canonical source or generator would reduce drift.

## Verification performed locally

- PineTS parse-and-run coverage for every current `.pine` file on 300 varied
  bars, including dojis.
- Initial-direction tie fixtures for all five structure engines.
- Enabled swing-filter fixtures with a zero midpoint for all five engines.
- Static regression checks for full Level 2 rematching, deferred section
  finalization, historical bounds, current documentation filenames, and local
  chart script coverage.
- `git diff --check` for whitespace errors.

## Verification still required in TradingView

- Compile every script in Pine Editor.
- Replay bullish and bearish structure boundaries, including an excluded first
  pullback and a section close coincident with a pivot transition.
- Compare both ambiguous-line policies against lower-timeframe data.
- Replay Type 2 target selection where a pending or confirmed bearish pivot is
  a confirmed BoS level-origin candle.
- Stress-test dense, long-history charts for execution time, collection size,
  and drawing-object behaviour.
