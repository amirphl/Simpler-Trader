# Bullish Scenario Detection — Implementation Reference

This reference documents the bullish-scenario feature implemented in:

- [`Bullish_Liquidity_Lines_Level_1_v2.pine`](Bullish_Liquidity_Lines_Level_1_v2.pine)
- [`Bullish_Liquidity_Lines_Level_2_v2.pine`](Bullish_Liquidity_Lines_Level_2_v2.pine)

It describes the implemented behavior, rather than prescribing a discretionary trading interpretation. The scripts evaluate only confirmed bars.

## Agreed decisions

The following is the decision record from the design questions and answers. It is phrased as the effective question and agreed answer, rather than as a verbatim chat transcript.

| Design question | Agreed answer implemented |
| --- | --- |
| Which liquidity lines can create a scenario? | Every **final historical** liquidity line in the respective script. Forming lines cannot create scenarios. |
| Does each script use the other script's lines? | No. Level 1 and Level 2 run independently and use only their own final lines. |
| Which confirmation reference is used: a pivot, BoS, CHoCH, or iCHoCH? | A bearish pivot high. BoS/CHoCH/iCHoCH remain structural context only and are never confirmation targets. |
| What does “most recent bearish pivot” mean? | The eligible bearish pivot with the latest **actual pivot candle**, not the latest candidate creation or confirmation bar. If two IDs share that candle, the higher ID is selected as a deterministic tie-breaker. |
| May a target pivot be pending/forming? | Yes. A pending pivot uses its running high and running-high candle; an alive pivot uses its confirmed pivot high and pivot candle. |
| May the target form after the liquidity sweep? | Yes, provided it exists before the later confirmation bar is processed. |
| Must a target be above the swept liquidity level? | Yes, strictly above it. Equality is not eligible. |
| Can the liquidity-sweep candle itself confirm? | No. A scenario opens on that candle and is first evaluated for confirmation on a later closed bar. |
| Does confirmation by sweeping an alive bearish target invalidate that target? | Yes. The scenario selects it from pre-bar state, then the target's normal lifecycle marks it `DEAD` on the same candle. |
| Can a source line produce several scenarios after repeated sweeps? | No. Every immutable final-line key can create exactly one scenario for the life of the indicator calculation, regardless of whether it later confirms or fails. |
| What sweep comparison is used? | The existing `Touch counts as hunt` setting. Disabled means strict penetration (`<` for lows and `>` for highs); enabled allows equality (`<=` / `>=`). |
| What happens when failure and confirmation occur on one candle? | Failure wins. The scenario becomes failed and does not confirm. |
| What does Level 2 use as its liquidity sweep level? | Its stored older-pivot liquidity level, not the price projected by its diagonal line drawing. |

## State and data model

Each script adds two internal record types.

### Bearish pivot

`BearishPivot` mirrors the bearish-pivot detector. It stores a creation bar, candidate bounds, running maximum and its candle, final pivot high and its candle, state, phase, and confirmation bar.

Its possible live states are:

- `PENDING`: a bearish candidate is still forming. For scenario targeting it contributes `runningMax` at `runningMaxBar`.
- `ALIVE`: confirmed and not yet swept. For scenario targeting it contributes `pivotHigh` at `pivotBar`.

`INVALID` and `DEAD` pivots are excluded. An alive bearish pivot becomes dead when a later candle hunts its high under the normal bearish-pivot lifecycle.

### Bullish scenario

`BullishScenario` stores:

- an internal sequence number;
- the immutable source liquidity-line key;
- the stored source liquidity level;
- the sweep bar;
- the currently recorded red-sequence low;
- whether the initial red sequence remains active;
- state: pending, confirmed, or failed;
- the confirmation target ID and high, if confirmation occurs; and
- one optional chart label.

`scenarioSequenceBySourceLineKey` is the authoritative one-scenario-per-line registry. Once a source key is entered, future sweeps of that line cannot open another scenario.

## Execution order on each confirmed bar

The order is intentional because it prevents a candle from creating its own bearish confirmation target.

1. Existing pending scenarios are updated **before** the current candle changes bearish-pivot state. Thus confirmation selects only a pre-bar pending/alive bearish pivot.
2. Internal bearish pivots process their usual destruction, pending update, confirmation/invalidation, candidate creation, and green-run tracking. If an alive pivot was the scenario target, the same confirmation candle subsequently makes that pivot dead as normal.
3. Existing bullish pivots and liquidity pairs update. A qualifying pair is either final immediately or remains a forming line until its required high sweep occurs.
4. Forming liquidity lines that receive their high sweep become final historical lines.
5. Final lines are checked for a low sweep and may open scenarios. This late placement lets a line that becomes final and is swept on the same bar open a scenario. It still cannot confirm until a later bar.

All operations are evaluated on closed bars (`barstate.isconfirmed`).

## Liquidity-line prerequisite

The scenario feature is downstream of the existing line-confirmation feature.

1. Two valid bullish pivots qualify for a line according to the script's existing Level 1 or Level 2 matching rules.
2. The pair is a dashed, configurable-color **forming line** until price sweeps the selected highest high between the pivots. `Include pivot candles in sweep high` controls whether the endpoint pivot candles participate in that maximum.
3. On that high sweep, the forming line becomes a solid, append-only final historical line.
4. Only then can a low sweep of the stored older-pivot low open a bullish scenario.

For Level 1 the final drawing is horizontal. For Level 2 the drawing is diagonal, but the scenario still compares price with the stored older-pivot low.

## Scenario lifecycle

### 1. Opening

For every final line that has never previously opened a scenario, the script checks the current low against the line's stored liquidity level with `f_lowHunted`.

If swept, it creates a pending scenario (`BL?`) and records that candle's low as `redSequenceLow`. The sweep candle may be red, green, or doji:

- A red sweep candle begins an active red sequence.
- A green or doji sweep candle records the same initial low but does not start a red sequence.

Several final lines swept by one candle each create their own scenario, even if their levels are identical. They remain independent because their source keys differ.

### 2. Initial red sequence

Only the uninterrupted red run that begins with the sweep candle is accumulated.

- Every consecutive later red candle updates `redSequenceLow` to the lower of its low and the stored low. It does not fail the scenario merely because it makes a lower low; it is part of the permitted initial red run.
- The first green candle or doji ends the run permanently.
- A later red candle does **not** begin a second accumulation run. Once the first run ends, every later candle uses the normal failure test.

### 3. Failure test

After the red sequence is complete, any applicable candle that sweeps below the stored `redSequenceLow` fails the scenario (`BL×`). The comparison again follows `Touch counts as hunt`.

`Include first green candle in scenario failure check` controls one boundary condition:

- Default `false`: the first green candle ends the red run but is not tested for failure. Normal failure checks begin on the following bar.
- `true`: the first green candle ends the run and is immediately tested against the completed red-sequence low.

A doji always ends the run and receives the normal failure test immediately; it is not subject to the first-green exemption.

### 4. Confirmation

If the scenario did not fail on that bar, the script dynamically selects the newest eligible pre-bar bearish pivot above the source liquidity level. If the current high sweeps its selected high, the scenario confirms (`BL✓`). Any candle color may confirm.

The target is not frozen at scenario creation. On every later pending-scenario bar it can change as a newer eligible bearish pivot appears or as an existing pending pivot's running-high candle changes. If no eligible target exists, the scenario remains pending without an expiry.

## Same-candle and boundary cases

### Low failure and high confirmation on the same candle

Failure is evaluated before target confirmation. A candle that sweeps both the applicable failure low and a bearish-pivot target high always produces `BL×`, never `BL✓`.

The first green candle has one deliberate exception: when `Include first green candle in scenario failure check` is disabled, its low is not failure-tested. It may therefore confirm by hunting the target high even if its low is below the recorded red-sequence low. Enable the setting to make that candle fail instead; failure then takes precedence.

### Dojis

A doji is `close == open`.

- It never extends the red sequence.
- When it is the first non-red candle after an active red run, it ends the run and is immediately eligible for normal failure testing.
- A doji sweep candle opens a scenario with no active red sequence; on following bars the normal failure rule applies.
- A doji may confirm if it does not fail and its high hunts the selected bearish target.

### Same-bar finalization and scenario opening

A candle may sweep the required high that promotes a forming liquidity line to final and also sweep its stored low. The implementation finalizes lines before opening scenarios, so that line opens a pending scenario on the same closed bar. It cannot confirm on that bar because scenarios are updated only when `bar_index > sweepBar`.

### Same-bar bearish pivot events

Scenarios are evaluated before bearish-pivot mutation.

- A newly created or newly confirmed bearish pivot on the current candle cannot be that candle's confirmation target.
- A previously alive bearish target can be selected and hunted for scenario confirmation; its ordinary lifecycle then marks it dead on that same candle.
- A pending target contributes its **pre-bar** running high. A current-bar higher wick cannot raise the target used for that bar's scenario confirmation.
- Pending targets are never force-confirmed, invalidated, or destroyed merely because a scenario uses them.

### Bearish pivot internal same-candle hunt rules

The mirrored bearish detector preserves its own candidate rules. In its normal phase, a candle that hunts both a pending candidate's low-confirmation level and high-invalidation level obeys the shared `If high and low are hunted on same candle` input:

- `Low wins`: confirm the bearish pivot.
- `High wins`: invalidate the bearish candidate.

This pivot-candidate rule is separate from scenario arbitration. Scenario failure always wins over scenario confirmation regardless of that input.

### Touch versus penetration

With `Touch counts as hunt = false`, equal prices do not sweep a low, line-confirmation high, or bearish target high. With it enabled, equality is sufficient everywhere these shared hunt helpers are used. The requirement that a bearish target be **above** the source liquidity level remains strict even when touch counting is enabled.

### Multiple scenarios and persistent lines

- A candle can open several scenarios by sweeping several final lines.
- Each scenario tracks its own low, target, state, and label.
- A final line is append-only. Scenario failure neither deletes nor invalidates its source line.
- A confirmed or failed scenario never reopens, even if price revisits the source level.

## Chart output and limits

The **Bullish scenarios** input group provides:

- `Show bullish scenarios` (default enabled);
- `Include first green candle in scenario failure check` (default disabled);
- independent colors for pending, confirmed, and failed labels.

Each scenario owns at most one compact label. Its text and color are updated in place from `BL?` to `BL✓` or `BL×`; state changes do not add transition labels. Disabling visibility suppresses new labels but does not disable the underlying scenario calculation or Data Window counts.

With Debug enabled, each script reports pending, confirmed, and failed scenario counts in the Data Window. As with all existing Pine drawings, the indicator declaration has a finite `max_labels_count` of 500; exceptionally dense histories can exhaust TradingView's label budget.

## Non-goals and interpretation limits

This feature does not use BoS, CHoCH, or iCHoCH lines as confirmation thresholds, does not infer intrabar ordering from OHLC data, does not create a timeout for unresolved scenarios, and does not constitute a trading recommendation. A completed-bar high and low can both be observed, but their intrabar order is unknowable to this implementation; the explicit failure-first rule resolves that ambiguity deterministically.
