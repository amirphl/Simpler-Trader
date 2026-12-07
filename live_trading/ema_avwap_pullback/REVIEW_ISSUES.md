# EMA/AVWAP change review issues

These issues were identified in the target-trailing and quality-workflow changes.
They remain open; the review did not implement fixes.

## High: LIVE exit protection depends on forming-candle data

In `positions.py`, `_manage_live_position_exits` checks the rigid and armed
target hard stops only after finding a snapshot and refreshing forming-candle
AVWAP for `ExitMode.LIVE`. A missing snapshot or failed refresh skips both the
local stop check and the retry to synchronize the hard stop with the exchange.
If the exchange stop update failed or was skipped, a position can remain open
after its intended hard stop is crossed. CLOSE mode checks protection before
refreshing AVWAP. Check existing protection and retry synchronization without
depending on a successful indicator refresh, and cover failures in tests.

## High: zero-gap backtest can miss the target crossing

In `backtest/ema_avwap_pullback_strategy.py`, target trailing is armed at the
end of a favorable OHLC path segment, not at the target crossing. With a long
target of 100, a zero trailing gap, and a segment from 99 to 101, the target
hard stop at 100 is installed only at 101, so the inclusive stop does not fire
at the crossing. The position may exit later at a better price or remain open,
overstating performance under the modeled continuous path. Process arming and
the inclusive hard-stop trigger at the crossing, including short positions and
gaps in regression coverage. Live polling can still miss a touch between quotes.

## Medium: quality workflow fails if the local `pyxt` checkout is included

The Python quality workflow runs `make lint`, which checks the repository tree.
The currently untracked `pyxt` checkout has seven Ruff errors, including a bare
`except` and duplicate definitions/imports. If that checkout is added to the
repository, the workflow will fail unless those errors are fixed or the intended
vendor exclusion is configured. The checkout is not part of this change.

## Review verification

The focused Bitunix client, EMA/AVWAP live-strategy, and backtest suites passed
112 tests using cached dependencies. They did not cover the two trading cases
above. Ruff reported seven errors in the untracked `pyxt` checkout.
