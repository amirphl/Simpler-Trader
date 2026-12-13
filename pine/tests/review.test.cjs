const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const { PineTS } = require("pinets");

const pineDir = path.resolve(__dirname, "..");
const scriptNames = fs
  .readdirSync(pineDir)
  .filter((name) => name.endsWith(".pine"))
  .sort();
const richScriptNames = ["Bullish_Liquidity_Lines_v2.pine", "Bullish_Scenarios_T2.pine"];
const structureScriptNames = scriptNames.filter((name) => !name.includes("Pivot_Detection"));

function readSource(name) {
  return fs.readFileSync(path.join(pineDir, name), "utf8");
}

function makeBars(ohlc) {
  return ohlc.map(([open, high, low, close], index) => ({
    time: index * 3600000,
    openTime: index * 3600000,
    closeTime: (index + 1) * 3600000 - 1,
    open,
    high,
    low,
    close,
    volume: 1000 + index,
  }));
}

function makeVariedBars(count = 300) {
  let seed = 0x5eed;
  const random = () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 0x100000000);
  const bars = [];
  let price = 100;
  for (let index = 0; index < count; index++) {
    const open = price;
    const close = index % 17 === 0 ? open : open + (random() - 0.48) * 8;
    const high = Math.max(open, close) + random() * 5;
    const low = Math.min(open, close) - random() * 5;
    bars.push({
      time: index * 3600000,
      openTime: index * 3600000,
      closeTime: (index + 1) * 3600000 - 1,
      open,
      high,
      low,
      close,
      volume: 1000 + index,
    });
    price = close;
  }
  return bars;
}

async function runPine(name, bars, transform = (source) => source) {
  const pine = new PineTS(bars, "TEST", "60");
  await pine.ready();
  return pine.run(transform(readSource(name)));
}

function enableType1(source) {
  return source.replace('input.bool(true, "Disable Type 1 scenarios"', 'input.bool(false, "Disable Type 1 scenarios"');
}

function enableDebug(source) {
  return source.replace('input.bool(false, "Show debug values', 'input.bool(true, "Show debug values');
}

for (const name of scriptNames) {
  test(`${name} executes on varied closed bars`, async () => {
    const context = await runPine(name, makeVariedBars());
    assert.ok(context.plots);
  });
}

test("all structure engines break an initial direction tie from the oldest non-doji", async (t) => {
  const bars = makeBars([
    [10, 11, 9, 11],
    [11, 12, 10, 11],
    [11, 12, 9, 10],
  ]);
  for (const name of structureScriptNames) {
    await t.test(name, async () => {
      const context = await runPine(name, bars, enableDebug);
      const values = context.plots["Direction (1 up / -1 down)"].data;
      assert.equal(values.at(-1).value, 1);
    });
  }
});

test("all structure engines reject a zero-midpoint swing when the filter is enabled", async (t) => {
  const bars = makeBars([
    [-12, -9, -13, -11],
    [-11, -8, -12, -10],
    [-10, -7, -11, -9],
    [-9, 10, -10, -10],
    [-10, 11, -10, -9],
  ]);
  for (const name of structureScriptNames) {
    await t.test(name, async () => {
      const context = await runPine(name, bars, (source) =>
        enableDebug(source).replace(/input\.float\(\s*0\.0,\s*"Minimum swing percent"/, 'input.float(1.0, "Minimum swing percent"'),
      );
      const plotName = name === "BoS_CHoCH_Detector.pine" ? "Confirmed BoS count" : name.includes("Pivot_Plus") ? "Active BOS count" : "All confirmed BOS records";
      const values = context.plots[plotName].data;
      assert.equal(values.at(-1).value, 0);
    });
  }
});

test("rich overlays retain the reviewed liquidity safeguards", () => {
  for (const name of ["Bullish_Liquidity_Lines_v2.pine", "Bullish_Scenarios_T2.pine"]) {
    const source = readSource(name);
    if (name === "Bullish_Scenarios_T2.pine") assert.match(source, /ambiguousLiquidityOutcome = input\.string\("Remove line"/);
    assert.match(source, /not section\.liquidityFinalized and section\.endBar <= bar_index/);
    assert.match(source, /if level2RepresentativesChanged\s*\n\s*\/\/[\s\S]*?f_clearAllLevel2LiquidityLines\(\)\s*\n\s*f_matchLevel2Representatives\(\)/);
    assert.doesNotMatch(source, /f_removeLevel2LiquidityPairsUsingPivot/);
    assert.match(source, /f_bosSwingPasses/);
    assert.match(source, /math\.abs\(\(bosLevel \+ chochLevel\) \/ 2\.0\)/);
    assert.doesNotMatch(source, /TODO|FIXME/);
  }
});

test("indicator drawing declarations stay within local Vela's supported limits", () => {
  for (const name of scriptNames) {
    const source = readSource(name);
    for (const match of source.matchAll(/\b(max_labels_count|max_lines_count|max_boxes_count)\s*=\s*(\d+)/g)) {
      assert.ok(Number(match[2]) >= 1 && Number(match[2]) <= 500, `${name}: ${match[1]}=${match[2]} exceeds Vela's supported range`);
    }
  }
});

test("historical access helpers enforce Pine's 5000-bar window", () => {
  for (const name of structureScriptNames) {
    const source = readSource(name);
    const highHelper = source.match(/f_highAt\([^)]*\) =>\s*\n\s*int (?:off|offset)[^\n]*\n(?:\s*\/\/[^\n]*\n)*[^\n]*/);
    assert.ok(highHelper, `${name} has a high helper`);
    assert.match(highHelper[0], /<= 5000/);
  }
});

test("the local chart lists every Pine script and documentation uses current filenames", () => {
  const html = readSource("index.html");
  for (const name of scriptNames) {
    assert.match(html, new RegExp(`value="${name.replaceAll(".", "\\.")}"`));
  }
  for (const name of fs.readdirSync(pineDir).filter((name) => name.endsWith(".md"))) {
    assert.doesNotMatch(readSource(name), /Bullish_Scenarios_T2_T3\.pine/);
  }
});


test("Type 2 zone entry respects the configured touch policy", () => {
  const source = readSource("Bullish_Scenarios_T2.pine");
  assert.match(source, /bool returnsOnThisBar = high > bullishZone\.upperBoundary and f_lowHunted\(low, bullishZone\.upperBoundary\)/);
  assert.match(source, /else if bullishZone\.state == BULLISH_ZONE_WAIT_ENTRY[\s\S]*?if f_lowHunted\(low, bullishZone\.upperBoundary\)/);
});

test("first red after a bullish candidate resolves its high and low sweeps", async (t) => {
  const names = ["Bullish_Pivot_Detection.pine", "Bullish_Pivot_Plus_BoS_CHoCH_Detector.pine", "Bullish_Liquidity_Lines_v2.pine", "Bullish_Scenarios_T2.pine"];
  for (const name of names) {
    for (const phase of ["immediate red", "green run", "normal"]) {
      for (const [label, finalBar, expectedAlive] of [
        ["high", [10, 13, 8, 9], 1],
        ["low", [9, 11, 6, 8], 0],
        ["both", [9, 13, 6, 8], 0],
      ]) {
        await t.test(`${name}: ${phase}, ${label} sweep`, async () => {
          const bars = makeBars([[11, 12, 8, 9], [9, 10, 7, 9.5], ...(phase === "green run" ? [[9.5, 11, 8, 10]] : phase === "normal" ? [[9.5, 11, 8, 9]] : []), finalBar]);
          const standalone = name === "Bullish_Pivot_Detection.pine";
          const combined = name === "Bullish_Pivot_Plus_BoS_CHoCH_Detector.pine";
          const context = await runPine(name, bars, (source) => source + `\nplot(array.size(${standalone || combined ? "alivePivots" : "alivePivotIds"}), "Test alive")\nplot(${combined ? "array.size(pendingPivots)" : `array.size(${standalone ? "pendingPivots" : "pendingBullishPivotIds"})`}, "Test pending")\n`);
          assert.equal(context.plots["Test alive"].data.at(-1).value, expectedAlive);
          assert.equal(context.plots["Test pending"].data.at(-1).value, 0);
        });
      }
    }
  }
});

test("first green after a bearish candidate resolves its low and high sweeps", async (t) => {
  const names = ["Bearish_Pivot_Detection.pine", "Bearish_Pivot_Plus_BoS_CHoCH_Detector.pine", "Bullish_Liquidity_Lines_v2.pine", "Bullish_Scenarios_T2.pine"];
  for (const name of names) {
    for (const extraRed of [false, true]) {
      for (const [label, finalBar, expectedAlive] of [
        ["low", [10, 12, 7, 11], 1],
        ["high", [11, 14, 9, 12], 0],
        ["both", [11, 14, 7, 12], 0],
      ]) {
        await t.test(`${name}: ${extraRed ? "red run" : "immediate green"}, ${label} sweep`, async () => {
          const bars = makeBars([[9, 12, 8, 11], [11, 13, 10, 10.5], ...(extraRed ? [[10.5, 12, 9, 10]] : []), finalBar]);
          const standalone = name === "Bearish_Pivot_Detection.pine";
          const combined = name === "Bearish_Pivot_Plus_BoS_CHoCH_Detector.pine";
          const context = await runPine(name, bars, (source) => source + `\nplot(array.size(${standalone || combined ? "alivePivots" : "aliveBearishPivotIds"}), "Test alive")\nplot(${combined ? "array.size(pendingPivots)" : `array.size(${standalone ? "pendingPivots" : "pendingBearishPivotIds"})`}, "Test pending")\n`);
          assert.equal(context.plots["Test alive"].data.at(-1).value, expectedAlive);
          assert.equal(context.plots["Test pending"].data.at(-1).value, 0);
        });
      }
    }
  }
});

test("combined and standalone structure use the same initial scan anchor", async () => {
  const bars = makeBars([[10, 15, 9, 11], [11, 12, 9, 10], [10, 12, 9, 11], [11, 11.5, 9, 10], [10, 13, 9.5, 12]]);
  for (const name of ["BoS_CHoCH_Detector.pine", "Bullish_Pivot_Plus_BoS_CHoCH_Detector.pine", "Bearish_Pivot_Plus_BoS_CHoCH_Detector.pine", "Bullish_Liquidity_Lines_v2.pine", "Bullish_Scenarios_T2.pine"]) {
    const context = await runPine(name, bars, (source) => source + '\nplot(anchorIndex, "Test anchor")\nplot(formingLevel, "Test level")\nplot(array.size(bosRecords), "Test BoS count")\n');
    assert.equal(context.plots["Test anchor"].data.at(-1).value, 0, name);
    assert.equal(context.plots["Test level"].data.at(-1).value, 15, name);
    assert.equal(context.plots["Test BoS count"].data.at(-1).value, 0, name);
  }
});

test("combined pivot and standalone pivot agree across varying candles and marker limits", async () => {
  const bars = makeVariedBars(300);
  const contexts = [];
  for (const name of ["Bullish_Pivot_Detection.pine", "Bullish_Pivot_Plus_BoS_CHoCH_Detector.pine"]) {
    contexts.push(await runPine(name, bars, (source) => source.replace("int MAX_MARKERS = 500", "int MAX_MARKERS = 2") + '\nplot(array.size(pendingPivots), "Test pending")\nplot(array.size(alivePivots), "Test alive")\nplot(array.size(liveMarkers), "Test live markers")\nplot(array.size(retiredMarkers), "Test retired markers")\n'));
  }
  for (const plot of ["Test pending", "Test alive", "Test live markers", "Test retired markers"]) {
    assert.deepEqual(contexts[0].plots[plot].data.map((v) => v.value), contexts[1].plots[plot].data.map((v) => v.value), plot);
  }
});

test("standalone and combined structure move the prior iCHoCH endpoint with the forming origin", async () => {
  const bars = makeVariedBars(3000);
  const names = ["BoS_CHoCH_Detector.pine", "Bullish_Pivot_Plus_BoS_CHoCH_Detector.pine"];
  const results = [];
  for (const name of names) {
    const standalone = name === names[0];
    const drawing = standalone ? "independentBeforeBosDrawing" : "independentChochBeforePotentialBosDrawing";
    const origin = standalone ? "formingLevelIndex" : "formingLevelLastUpdatedIndex";
    const context = await runPine(name, bars, (source) => source + `\nplot(not na(${drawing}) ? line.get_x2(${drawing}) : na, "Test endpoint")\nplot(not na(${drawing}) ? ${origin} : na, "Test origin")\n`);
    results.push(context);
  }
  const endpoints = results[0].plots["Test endpoint"].data.map((v) => v.value);
  const origins = results[0].plots["Test origin"].data.map((v) => v.value);
  assert.ok(endpoints.some((value, i) => i > 0 && Number.isFinite(value) && Number.isFinite(endpoints[i - 1]) && value !== endpoints[i - 1]), "fixture must move an existing endpoint");
  for (let i = 0; i < endpoints.length; i++) {
    if (Number.isFinite(endpoints[i])) assert.equal(endpoints[i], origins[i] - 1);
  }
  assert.deepEqual(endpoints, results[1].plots["Test endpoint"].data.map((v) => v.value));
});

test("combined bearish pivot matches standalone state and marker management", async () => {
  const bars = makeVariedBars(300);
  const contexts = [];
  for (const name of ["Bearish_Pivot_Detection.pine", "Bearish_Pivot_Plus_BoS_CHoCH_Detector.pine"]) {
    contexts.push(await runPine(name, bars, (source) => source.replace("int MAX_MARKERS = 500", "int MAX_MARKERS = 2") + '\nplot(array.size(pendingPivots), "Test pending")\nplot(array.size(alivePivots), "Test alive")\nplot(array.size(liveMarkers), "Test live markers")\nplot(array.size(retiredMarkers), "Test retired markers")\n'));
  }
  for (const plot of ["Test pending", "Test alive", "Test live markers", "Test retired markers"]) {
    assert.deepEqual(contexts[0].plots[plot].data.map((v) => v.value), contexts[1].plots[plot].data.map((v) => v.value), plot);
  }
});

test("liquidity and scenario overlays recycle retired pivot markers", async () => {
  const ohlc = [];
  for (let i = 0; i < 8; i++) {
    const base = 100 - i * 5;
    ohlc.push([base + 10, base + 11, base + 9, base + 10], [base + 10, base + 12, base + 8, base + 9], [base + 9, base + 13, base + 8, base + 12]);
  }
  const bars = makeBars(ohlc);
  for (const name of ["Bullish_Liquidity_Lines_v2.pine", "Bullish_Scenarios_T2.pine"]) {
    const context = await runPine(name, bars, (source) => source.replace("int MAX_PIVOT_MARKERS = 500", "int MAX_PIVOT_MARKERS = 2").replace('input.bool(false, "Show pivot markers"', 'input.bool(true, "Show pivot markers"') + '\nplot(array.size(livePivotMarkers), "Test live")\nplot(array.size(retiredPivotMarkers), "Test retired")\n');
    const live = context.plots["Test live"].data.map((v) => v.value);
    const retired = context.plots["Test retired"].data.map((v) => v.value);
    assert.ok(retired.some((v) => v > 0), name);
    assert.ok(live.every((v, i) => v + retired[i] <= 2), name);
  }
});

test("both-level sweeps invalidate bullish and bearish candidates in every phase", async (t) => {
  const cases = [
    {names: ["Bullish_Pivot_Detection.pine", "Bullish_Pivot_Plus_BoS_CHoCH_Detector.pine", "Bullish_Liquidity_Lines_v2.pine", "Bullish_Scenarios_T2.pine"], setup: [[11, 12, 8, 9], [9, 10, 7, 9.5]], sweeps: [[9.5, 13, 6, 10], [10, 13, 6, 9], [9.5, 13, 6, 9.5]], run: [9.5, 11, 8, 10], normal: [9.5, 11, 8, 9], richAlive: "alivePivotIds"},
    {names: ["Bearish_Pivot_Detection.pine", "Bearish_Pivot_Plus_BoS_CHoCH_Detector.pine", "Bullish_Liquidity_Lines_v2.pine", "Bullish_Scenarios_T2.pine"], setup: [[9, 12, 8, 11], [11, 13, 10, 10.5]], sweeps: [[10, 14, 7, 9], [11, 14, 7, 12], [10, 14, 7, 10]], run: [10.5, 12, 9, 10], normal: [10.5, 12, 9, 11], richAlive: "aliveBearishPivotIds"},
  ];
  for (const c of cases) for (const name of c.names) for (const phase of ["waiting", "run", "normal"]) for (const sweep of c.sweeps) {
    await t.test(`${name}, ${phase}, ${sweep[3] > sweep[0] ? "green" : sweep[3] < sweep[0] ? "red" : "doji"}`, async () => {
      const bars = makeBars([...c.setup, ...(phase === "normal" ? [c.normal] : phase === "run" ? [c.run] : []), sweep]);
      const standalone = name.includes("Pivot_Detection") || name.includes("Pivot_Plus");
      const context = await runPine(name, bars, (source) => source.replace("if barstate.isconfirmed and green and redCount > 0", `if barstate.isconfirmed and green and redCount > 0 and bar_index < ${bars.length - 1}`).replace("if barstate.isconfirmed and red and greenCount > 0", `if barstate.isconfirmed and red and greenCount > 0 and bar_index < ${bars.length - 1}`).replace("if barstate.isconfirmed and red and bearGreenCount > 0", `if barstate.isconfirmed and red and bearGreenCount > 0 and bar_index < ${bars.length - 1}`) + `\nplot(array.size(${standalone ? "alivePivots" : c.richAlive}), "Test alive")\nplot(array.size(${standalone ? "pendingPivots" : c.richAlive === "alivePivotIds" ? "pendingBullishPivotIds" : "pendingBearishPivotIds"}), "Test pending")\n`);
      assert.equal(context.plots["Test alive"].data.at(-1).value, 0);
      assert.equal(context.plots["Test pending"].data.at(-1).value, 0);
    });
  }
});

test("label categories retain independent quotas", async () => {
  const bars = makeBars([[10, 11, 9, 10], [10, 11, 9, 10], [10, 11, 9, 10]]);
  for (const name of ["Bullish_Liquidity_Lines_v2.pine", "Bullish_Scenarios_T2.pine"]) {
    const pools = ["liquidityIdLabels", "scenarioMarkers", ...(name.includes("Scenarios") ? ["zoneMarkers"] : [])];
    const extra = pools.map((pool) => `f_reserveCategoryLabel(${pool}, 2)\narray.push(${pool}, label.new(bar_index, high, "test"))\nplot(array.size(${pool}), "test ${pool}")`).join("\n");
    const context = await runPine(name, bars, (source) => source + "\n" + extra + "\n");
    for (const pool of pools) assert.deepEqual(context.plots[`test ${pool}`].data.map((v) => v.value), [1, 2, 2], `${name}: ${pool}`);
  }
});

test("liquidity scenarios follow the first new bearish candidate without an extra red/green run", async (t) => {
  const cases = [
    {label: "green sweep links the next candidate and confirms its high break", bars: [[10, 12, 9.5, 11], [11, 14, 8, 12], [12, 13, 8.5, 11], [11, 15, 8.2, 14]], states: [0, 0, 1], linked: [0, 1, 1]},
    {label: "touch mode does not reject the candle initializing the sequence low", touch: true, bars: [[10, 12, 9.5, 11], [11, 14, 8, 12], [12, 13, 8.5, 11], [11, 15, 8.2, 14]], states: [0, 0, 1], linked: [0, 1, 1]},
    {label: "touch mode still rejects a later candle touching the initialized low", touch: true, bars: [[10, 12, 9.5, 11], [11, 14, 8, 12], [12, 13, 8.5, 11], [11, 13, 8.5, 10]], states: [0, 0, 2], linked: [0, 1, 1]},
    {label: "linked candidate's low break rejects", bars: [[10, 12, 9.5, 11], [11, 14, 8, 12], [12, 13, 8.5, 11], [11, 13, 7, 10]], states: [0, 0, 2], linked: [0, 1, 1]},
    {label: "lower-low failure rejects while the candidate is still pending", bars: [[10, 12, 9.5, 11], [11, 14, 8, 12], [12, 13, 8.5, 11], [11, 13, 8.2, 12]], states: [0, 0, 2], linked: [0, 1, 1]},
    {label: "candidate's trigger candle rejects below the tracked low", bars: [[11, 12, 10, 10], [10, 11, 8, 9], [9, 12, 8.5, 11], [11, 12, 7, 10]], states: [0, 0, 2], linked: [0, 0, 0]},
    {label: "red and green lows are retained before linking", bars: [[11, 12, 10, 10], [10, 11, 8, 9], [9, 13, 7, 12], [12, 12.5, 7.5, 11]], states: [0, 0, 0], linked: [0, 0, 1], lows: [8, 7, 7]},
    {label: "an eligible prior bearish pivot can still confirm before linking", bars: [[11, 12, 10, 10], [10, 12, 8, 11], [11, 14, 9, 13]], states: [0, 1], linked: [0, 0], existingTarget: true},
  ];
  for (const name of richScriptNames) for (const sourceLevel of [1, 2]) {
    for (const fixture of cases) await t.test(`${name}, Level ${sourceLevel}: ${fixture.label}`, async () => {
      const pool = sourceLevel === 1 ? "historicalLiquidityLines" : "level2HistoricalLiquidityLines";
      const resolved = fixture.states.at(-1) !== 0;
      const bars = resolved ? [...fixture.bars, [100, 120, 1, 110]] : fixture.bars;
      const context = await runPine(name, makeBars(bars), (source) => enableType1(source)
        .replace('input.bool(false, "Touch counts as hunt"', `input.bool(${fixture.touch ? "true" : "false"}, "Touch counts as hunt"`)
        .replace(
        "    f_openBullishScenarios(red)",
        `    if bar_index == 1\n        array.push(${pool}, HistoricalLiquidityLine.new(sequenceNumber = 1, key = "test-source", level = 9.0))\n${fixture.existingTarget ? "        array.push(bearishCandidates, BearishPivot.new(createdBar = 0, pivotHigh = 13.0, pivotBar = 0, state = ALIVE, confirmedBar = 0))\n        array.push(aliveBearishPivotIds, 0)\n" : ""}    f_openBullishScenarios(red)`,
      ) + `
float testState = na
float testLinked = na
float testLow = na
float testRegionLeft = na
float testRegionRight = na
float testRegionTop = na
float testRegionBottom = na
if array.size(bullishScenarios) > 0
    BullishScenario scenario = array.get(bullishScenarios, 0)
    testState := scenario.state
    testLinked := na(scenario.linkedPivotId) ? 0 : 1
    testLow := scenario.sequenceLow
    if not na(scenario.region)
        testRegionLeft := box.get_left(scenario.region)
        testRegionRight := box.get_right(scenario.region)
        testRegionTop := box.get_top(scenario.region)
        testRegionBottom := box.get_bottom(scenario.region)
plot(testState, "Test scenario state")
plot(testLinked, "Test scenario linked")
plot(testLow, "Test scenario low")
plot(testRegionLeft, "Test region left")
plot(testRegionRight, "Test region right")
plot(testRegionTop, "Test region top")
plot(testRegionBottom, "Test region bottom")
plot(array.size(scenarioRegions), "Test region count")
`);
      const values = (plot) => context.plots[plot].data.slice(1).map((v) => v.value);
      const extend = (expected) => resolved ? [...expected, expected.at(-1)] : expected;
      assert.deepEqual(values("Test scenario state"), extend(fixture.states));
      assert.deepEqual(values("Test scenario linked"), extend(fixture.linked));
      if (fixture.lows) assert.deepEqual(values("Test scenario low"), extend(fixture.lows));
      assert.deepEqual(values("Test region count"), extend(fixture.states).map((state) => state === 0 ? 0 : 1));
      for (let i = 0; i < fixture.states.length; i++) {
        if (fixture.states[i] === 0) {
          assert.ok(!Number.isFinite(values("Test region left")[i]), "pending scenarios have no rectangle");
        }
      }
      if (resolved) {
        const interval = fixture.bars.slice(1);
        for (const [plot, expected] of [
          ["Test region left", 3600000],
          ["Test region right", (fixture.bars.length - 1) * 3600000],
          ["Test region top", Math.max(...interval.map((bar) => bar[1]))],
          ["Test region bottom", Math.min(...interval.map((bar) => bar[2]))],
        ]) {
          assert.deepEqual(values(plot).slice(-2), [expected, expected], `${plot} must freeze at resolution`);
        }
      }
    });
  }
});

for (const name of richScriptNames) test(`${name}: ownership diagnostics distinguish within-section and cross-section pivot reuse`, async () => {
  const fixture = `
if barstate.islast
    array.clear(historicalLiquidityLines)
    array.clear(formingLiquidityLines)
    array.clear(liquiditySections)
    int bosId = f_addBosSection(0, true)
    int chochId = f_addIndependentChochSection(0, false)
    f_closeSection(bosId, 3)
    LiquiditySection bosSection = array.get(liquiditySections, bosId)
    bosSection.liquidityFinalized := true
    array.set(liquiditySections, bosId, bosSection)
    array.push(historicalLiquidityLines, HistoricalLiquidityLine.new(sequenceNumber = 41, sectionId = bosId, olderPivotId = 1, newerPivotId = 2, olderPivotBar = 0, newerPivotBar = 1, level = 9.0, newerPivotLevel = 9.2))
    array.push(historicalLiquidityLines, HistoricalLiquidityLine.new(sequenceNumber = 42, sectionId = bosId, olderPivotId = 2, newerPivotId = 3, olderPivotBar = 1, newerPivotBar = 2, level = 9.2, newerPivotLevel = 9.4))
    array.push(formingLiquidityLines, FormingLiquidityLine.new(sectionId = chochId, olderPivotId = 2, newerPivotId = 4, olderPivotBar = 1, newerPivotBar = 3, level = 9.2, newerPivotLevel = 9.6))
    f_updateLiquidityDiagnostics()
`;
  const bars = makeBars(Array.from({length: 5}, () => [10, 11, 9, 10]));
  const context = await runPine(name, bars, (source) => source + fixture);
  const tableText = JSON.stringify(context.plots.__tables__.data);
  const labelText = JSON.stringify(context.plots.__labels__.data);
  for (const text of ["Same S reuse: 1", "Cross S reuse: 1", "All L1: 3", "S0 BoS frozen [0..3]", "S1 iCHoCH active [0..4]", "P2@1", "L1 ? forming"]) {
    assert.ok(tableText.includes(text), text);
  }
  assert.ok(labelText.includes("L1 #41 confirmed | S0"));
  assert.ok(labelText.includes("P1 -> P2"));
  assert.ok(labelText.includes("P2 -> P3"));
  assert.ok(labelText.includes("P2 -> P4"));

  // The display cap must not hide reuse from the counts over the full registry.
  const limited = await runPine(name, bars, (source) => source.replace('input.int(12, "Recent Level 1 lines to annotate"', 'input.int(1, "Recent Level 1 lines to annotate"') + fixture);
  const limitedTable = JSON.stringify(limited.plots.__tables__.data);
  assert.ok(limitedTable.includes("Showing: 1"));
  assert.ok(limitedTable.includes("Same S reuse: 1"));
  assert.ok(limitedTable.includes("Cross S reuse: 1"));
  assert.ok(limitedTable.includes("L1 ? forming"), "the newest endpoint must be displayed first");
  assert.ok(!limitedTable.includes("L1 #41 confirmed"));

  const focused = await runPine(name, bars, (source) => source
    .replace('input.int(12, "Recent Level 1 lines to annotate"', 'input.int(1, "Recent Level 1 lines to annotate"')
    .replace('input.int(0, "Focus confirmed Level 1 line ID (0 = recent)"', 'input.int(41, "Focus confirmed Level 1 line ID (0 = recent)"') + fixture);
  const focusedTable = JSON.stringify(focused.plots.__tables__.data);
  assert.ok(focusedTable.includes("L1 focus #41"));
  assert.ok(focusedTable.includes("L1 #41 confirmed"), "an older focused line must take priority over newer lines");
  assert.ok(!focusedTable.includes("L1 ? forming"));
});

for (const name of richScriptNames) test(`${name}: ownership diagnostics preserve ordinary indicator outputs`, async () => {
  const bars = makeVariedBars(150);
  const enabled = await runPine(name, bars, enableDebug);
  const disabled = await runPine(name, bars, (source) => enableDebug(source).replace('input.bool(true, "Show Level 1 ownership diagnostics"', 'input.bool(false, "Show Level 1 ownership diagnostics"'));
  for (const [title, plot] of Object.entries(enabled.plots)) {
    if (!title.startsWith("__")) assert.deepEqual(plot.data, disabled.plots[title].data, title);
  }
});

test("Type 1 regions and Type 2 zones share a bounded box budget without reviving evicted drawings", async () => {
  const context = await runPine("Bullish_Scenarios_T2.pine", makeBars(Array.from({length: 5}, () => [10, 11, 9, 10])), (source) =>
    enableType1(source).replace("int MAX_REGION_BOXES = 500", "int MAX_REGION_BOXES = 2") + `
if bar_index == 1
    box drawing = box.new(left = time, top = high, right = time, bottom = low, xloc = xloc.bar_time)
    f_registerRegionBox(drawing)
    label marker = label.new(x = bar_index, y = high, text = "test Type 2")
    array.push(zoneMarkers, marker)
    array.push(bullishZones, BullishZone.new(sourceBar = bar_index, createdBar = bar_index, state = BULLISH_ZONE_CONFIRMED, drawing = drawing, marker = marker))
else if bar_index < 4
    array.push(bullishScenarios, BullishScenario.new(state = 1, sweepTime = time, regionHigh = high, regionLow = low, region = na))
    f_drawResolvedScenarioRegions()
f_trimBullishZoneDrawings()
float testZoneVisible = 0
float testZoneState = na
if array.size(bullishZones) > 0
    BullishZone zone = array.get(bullishZones, 0)
    testZoneVisible := na(zone.drawing) ? 0 : 1
    testZoneState := zone.state
plot(array.size(retainedRegionBoxes), "Test retained boxes")
plot(array.size(scenarioRegions), "Test retained Type 1")
plot(array.size(bullishScenarios), "Test logical Type 1")
plot(testZoneVisible, "Test Type 2 visible")
plot(testZoneState, "Test Type 2 state")
plot(array.size(zoneMarkers), "Test Type 2 labels")
`);
  const values = (plot) => context.plots[plot].data.map((v) => v.value);
  assert.deepEqual(values("Test retained boxes"), [1, 2, 2, 2, 2]);
  assert.deepEqual(values("Test retained Type 1"), [1, 1, 1, 2, 2]);
  assert.deepEqual(values("Test logical Type 1"), [1, 1, 2, 3, 3]);
  assert.deepEqual(values("Test Type 2 visible"), [0, 1, 1, 0, 0]);
  assert.deepEqual(values("Test Type 2 state").slice(1), [3, 3, 3, 3]);
  assert.deepEqual(values("Test Type 2 labels"), [0, 1, 1, 0, 0]);
});

for (const name of richScriptNames) test(`${name}: Level 1 seals closed sections on the structural bar after pivot transitions`, async () => {
  const source = readSource(name);
  const finalizeCall = source.lastIndexOf("    f_finalizeClosedLiquiditySections()");
  assert.ok(finalizeCall > source.indexOf("    f_resolveScenarioBearishPivots(createdBearishPivotIdThisBar, green)"));
  assert.equal(source.indexOf("    f_finalizeClosedLiquiditySections()"), finalizeCall);

  const context = await runPine(name, makeVariedBars(1500), (source) => source.replace("// Visual endpoints follow the current region even before this candle closes.", `
int testDueNow = 0
if array.size(liquiditySections) > 0
    for sectionId = 0 to array.size(liquiditySections) - 1
        LiquiditySection section = array.get(liquiditySections, sectionId)
        bool provisional = not na(independentChochBeforePotentialBosSectionId) and sectionId == independentChochBeforePotentialBosSectionId
        if not section.active and not section.liquidityFinalized and not provisional
            testDueNow += 1
// Visual endpoints follow the current region even before this candle closes.
`) + `
var array<int> testSealedIds = array.new_int()
var int testPreviousProvisionalId = na
int testUnsealed = 0
int testNewlySealed = 0
int testResolved = 0
if array.size(liquiditySections) > 0
    for sectionId = 0 to array.size(liquiditySections) - 1
        LiquiditySection section = array.get(liquiditySections, sectionId)
        bool provisional = not na(independentChochBeforePotentialBosSectionId) and sectionId == independentChochBeforePotentialBosSectionId
        if not section.active and not provisional
            if not section.liquidityFinalized
                testUnsealed += 1
            if section.liquidityFinalized and not array.includes(testSealedIds, sectionId)
                array.push(testSealedIds, sectionId)
                testNewlySealed += 1
                if not na(testPreviousProvisionalId) and sectionId == testPreviousProvisionalId
                    testResolved += 1
testPreviousProvisionalId := independentChochBeforePotentialBosSectionId
plot(testUnsealed, "Test unsealed")
plot(testNewlySealed, "Test newly sealed")
plot(testDueNow, "Test due on current bar")
plot(testResolved, "Test resolved")
`);
  const values = (plot) => context.plots[plot].data.map((v) => v.value);
  assert.ok(values("Test unsealed").every((value) => value === 0), "closed sections must be sealed before the bar ends");
  for (const plot of ["Test newly sealed", "Test due on current bar", "Test resolved"]) {
    assert.ok(values(plot).some((value) => value > 0), `fixture must exercise ${plot}`);
  }
});

for (const name of structureScriptNames.filter((name) => !richScriptNames.includes(name))) test(`${name}: open iCHoCH marker extends through the live candle`, async () => {
  const drawing = name === "BoS_CHoCH_Detector.pine" ? "independentDrawing" : "activeIndependentChochDrawing";
  const marker = `if not na(${drawing})\n    line.set_x2(${drawing}, bar_index)`;
  const context = await runPine(name, makeBars(Array.from({length: 5}, () => [10, 11, 9, 10])), (source) => source
    .replaceAll("barstate.isconfirmed", "(bar_index < 4)")
    .replace(marker, `
var line testClosedDrawing = na
if bar_index == 0 or bar_index == 3
    ${drawing} := line.new(x1 = bar_index, y1 = low, x2 = bar_index, y2 = low)
if bar_index == 2
    line.set_x2(${drawing}, 2)
    testClosedDrawing := ${drawing}
    ${drawing} := na
${marker}
plot(not na(${drawing}) ? line.get_x2(${drawing}) : na, "Test open end")
plot(not na(testClosedDrawing) ? line.get_x2(testClosedDrawing) : na, "Test closed end")
`));
  const ends = context.plots["Test open end"].data.map((v) => v.value);
  assert.deepEqual(ends.slice(0, 2), [0, 1]);
  assert.deepEqual(ends.slice(3), [3, 4]);
  assert.deepEqual(context.plots["Test closed end"].data.slice(2).map((v) => v.value), [2, 2, 2]);
});

for (const name of richScriptNames) test(`${name}: iCHoCH marker reaches the live region end and freezes when closed`, async () => {
  const bars = makeBars(Array.from({length: 5}, () => [10, 11, 9, 10]));
  const context = await runPine(name, bars, (source) => source
    .replaceAll("barstate.isconfirmed", "(bar_index < 4)")
    .replace("// Visual endpoints follow the current region even before this candle closes.", `
if bar_index == 0
    activeIndependentChochSectionId := f_addIndependentChochSection(0, false)
if bar_index == 2
    f_closeSection(activeIndependentChochSectionId, 1)
    activeIndependentChochSectionId := f_addIndependentChochSection(2, false)
// Visual endpoints follow the current region even before this candle closes.
`) + `
LiquiditySection testOpen = array.get(liquiditySections, activeIndependentChochSectionId)
float testClosedEnd = na
if array.size(liquiditySections) > 1
    LiquiditySection testClosed = array.get(liquiditySections, 0)
    testClosedEnd := line.get_x2(testClosed.independentChochDrawing)
plot(line.get_x2(testOpen.independentChochDrawing), "Test open marker end")
plot(testClosedEnd, "Test closed marker end")
`);
  assert.deepEqual(context.plots["Test open marker end"].data.map((v) => v.value), [0, 1, 2, 3, 4]);
  assert.deepEqual(context.plots["Test closed marker end"].data.slice(2).map((v) => v.value), [1, 1, 1]);
});

for (const name of richScriptNames) test(`${name}: retrospective iCHoCH replaces empty or overlapping frozen BoS output`, async (t) => {
  for (const origin of [0, 2]) await t.test(`new origin ${origin}`, async () => {
    const context = await runPine(name, makeBars(Array.from({length: 5}, (_, i) => [10, 12, 9 + i * 0.2, 10])), (source) => source + `
if barstate.islast
    array.clear(liquiditySections)
    array.clear(candidates)
    array.clear(activeBullishPivotIds)
    for i = 0 to 3
        float level = 9.0 + i * 0.2
        array.push(candidates, Pivot.new(createdBar = i, minLow = level, minLowBar = i, runningMin = level, runningMinBar = i, pivotLow = level, pivotBar = i, state = ALIVE, phase = NORMAL, confirmedBar = i, hunted = false))
        array.push(activeBullishPivotIds, i)
    int oldId = f_addBosSection(0, false)
    f_rebuildLiquiditySection(oldId)
    f_closeSection(oldId, 3)
    f_finalizeClosedLiquiditySections()
    f_refreshLevel2Representatives()
    HistoricalLiquidityLine oldSource = array.get(historicalLiquidityLines, 0)
    array.push(bullishScenarios, BullishScenario.new(sequenceNumber = 1, sourceLineKey = oldSource.key, sourceLineSequenceNumber = oldSource.sequenceNumber, sourceLevel = 1, liquidityLevel = oldSource.level, sweepBar = bar_index, sequenceLow = low, phase = SCENARIO_WAIT_RED, state = 0))
    map.put(scenarioSequenceBySourceLineKey, oldSource.key, 1)
    int newId = f_addIndependentChochSection(${origin}, false)
    LiquiditySection revised = array.get(liquiditySections, oldId)
    int testReopened = revised.liquidityFinalized ? 0 : 1
    f_rebuildDirtyClosedLiquiditySections()
    f_rebuildLiquiditySection(newId)
    bool changed = f_refreshLevel2Representatives()
    if changed
        f_clearAllLevel2LiquidityLines()
        f_matchLevel2Representatives()
    f_finalizeClosedLiquiditySections()
    revised := array.get(liquiditySections, oldId)
    int oldLines = 0
    int newLines = 0
    if array.size(historicalLiquidityLines) > 0
        for i = 0 to array.size(historicalLiquidityLines) - 1
            HistoricalLiquidityLine ln = array.get(historicalLiquidityLines, i)
            if ln.sectionId == oldId
                oldLines += 1
            if ln.sectionId == newId
                newLines += 1
    BullishScenario snapshot = array.get(bullishScenarios, 0)
    plot(revised.endBar, "Test old endpoint")
    plot(testReopened, "Test finalization reopened")
    plot(revised.liquidityFinalized ? 1 : 0, "Test finalized now")
    plot(oldLines, "Test retained old lines")
    plot(newLines, "Test replacement lines")
    plot(na(revised.representativePivotId) ? -1 : revised.representativePivotId, "Test old representative")
    plot(changed ? 1 : 0, "Test representatives changed")
    plot(snapshot.state, "Test snapshot state")
    plot(snapshot.sourceLineKey == oldSource.key and snapshot.liquidityLevel == oldSource.level and snapshot.sourceLineSequenceNumber == oldSource.sequenceNumber ? 1 : 0, "Test snapshot preserved")
    plot(map.contains(scenarioSequenceBySourceLineKey, oldSource.key) ? 1 : 0, "Test source remains used")
    f_updateLiquidityDiagnostics()
`);
    const last = (title) => context.plots[title].data.at(-1).value;
    assert.equal(last("Test old endpoint"), origin - 1);
    assert.equal(last("Test finalization reopened"), 1);
    assert.equal(last("Test finalized now"), 1);
    assert.equal(last("Test retained old lines"), origin === 0 ? 0 : 1);
    assert.equal(last("Test replacement lines"), origin === 0 ? 2 : 1);
    assert.equal(last("Test old representative"), origin === 0 ? -1 : 0);
    assert.equal(last("Test representatives changed"), 1);
    assert.equal(last("Test snapshot state"), 0);
    assert.equal(last("Test snapshot preserved"), 1);
    assert.equal(last("Test source remains used"), 1);
    assert.ok(JSON.stringify(context.plots.__tables__.data).includes("Cross S reuse: 0"));
  });
});

for (const name of richScriptNames) test(`${name}: a retrospective start reconciles every frozen owner and its iCHoCH marker`, async () => {
  const context = await runPine(name, makeBars(Array.from({length: 6}, () => [10, 12, 9, 10])), (source) => source + `
if barstate.islast
    array.clear(liquiditySections)
    int first = f_addIndependentChochSection(0, false)
    int middle = f_addBosSection(2, false)
    int last = f_addIndependentChochSection(4, false)
    f_closeSection(last, 5)
    f_finalizeClosedLiquiditySections()
    int replacement = f_addIndependentChochSection(1, false)
    f_rebuildDirtyClosedLiquiditySections()
    f_finalizeClosedLiquiditySections()
    LiquiditySection firstSection = array.get(liquiditySections, first)
    LiquiditySection middleSection = array.get(liquiditySections, middle)
    LiquiditySection lastSection = array.get(liquiditySections, last)
    LiquiditySection currentSection = array.get(liquiditySections, replacement)
    plot(firstSection.endBar, "Test first end")
    plot(middleSection.endBar, "Test middle end")
    plot(lastSection.endBar, "Test last end")
    plot(line.get_x2(firstSection.independentChochDrawing), "Test retained marker end")
    plot(na(lastSection.independentChochDrawing) ? 0 : 1, "Test replaced marker visible")
    plot(currentSection.startBar, "Test new start")
    plot(array.size(liquiditySections), "Test stable section IDs")
`);
  const last = (title) => context.plots[title].data.at(-1).value;
  for (const title of ["Test first end", "Test middle end", "Test last end", "Test retained marker end", "Test replaced marker visible"]) assert.equal(last(title), 0, title);
  assert.equal(last("Test new start"), 1);
  assert.equal(last("Test stable section IDs"), 4);
});

for (const name of richScriptNames) test(`${name}: structural regions and retained Level 1 endpoints remain disjoint through retrospective reversals`, async () => {
  const context = await runPine(name, makeVariedBars(3000), (source) => source + `
int testOverlap = 0
int testRetired = 0
int testPreviousEnd = -1
if array.size(liquiditySections) > 0
    for i = 0 to array.size(liquiditySections) - 1
        LiquiditySection section = array.get(liquiditySections, i)
        int sectionEnd = section.active ? bar_index : section.endBar
        if not na(sectionEnd) and sectionEnd >= section.startBar
            if section.startBar <= testPreviousEnd
                testOverlap += 1
            testPreviousEnd := sectionEnd
        else if not section.active
            testRetired += 1
array<int> testSectionIds = array.new_int()
array<int> testPivotIds = array.new_int()
array<int> testPivotBars = array.new_int()
if array.size(historicalLiquidityLines) > 0
    for i = 0 to array.size(historicalLiquidityLines) - 1
        HistoricalLiquidityLine ln = array.get(historicalLiquidityLines, i)
        array.push(testSectionIds, ln.sectionId)
        array.push(testSectionIds, ln.sectionId)
        array.push(testPivotIds, ln.olderPivotId)
        array.push(testPivotIds, ln.newerPivotId)
        array.push(testPivotBars, ln.olderPivotBar)
        array.push(testPivotBars, ln.newerPivotBar)
if array.size(formingLiquidityLines) > 0
    for i = 0 to array.size(formingLiquidityLines) - 1
        FormingLiquidityLine ln = array.get(formingLiquidityLines, i)
        array.push(testSectionIds, ln.sectionId)
        array.push(testSectionIds, ln.sectionId)
        array.push(testPivotIds, ln.olderPivotId)
        array.push(testPivotIds, ln.newerPivotId)
        array.push(testPivotBars, ln.olderPivotBar)
        array.push(testPivotBars, ln.newerPivotBar)
int testOutside = 0
int testReused = 0
map<int, bool> testUsed = map.new<int, bool>()
if array.size(testSectionIds) > 0
    for i = 0 to array.size(testSectionIds) - 1
        LiquiditySection owner = array.get(liquiditySections, array.get(testSectionIds, i))
        int ownerEnd = owner.active ? bar_index : owner.endBar
        int pivotBar = array.get(testPivotBars, i)
        if pivotBar < owner.startBar or pivotBar > ownerEnd
            testOutside += 1
        int pivotId = array.get(testPivotIds, i)
        if map.contains(testUsed, pivotId)
            testReused += 1
        map.put(testUsed, pivotId, true)
plot(testOverlap, "Test overlapping regions")
plot(testOutside, "Test outside endpoints")
plot(testReused, "Test reused endpoints")
plot(testRetired, "Test retired sections")
plot(array.size(testPivotIds), "Test retained endpoints")
`);
  const values = (title) => context.plots[title].data.map((v) => v.value);
  for (const title of ["Test overlapping regions", "Test outside endpoints", "Test reused endpoints"]) {
    const first = values(title).findIndex((value) => value !== 0);
    assert.equal(first, -1, `${title} first fails at candle ${first}`);
  }
  assert.ok(values("Test retired sections").some((v) => v > 0), "fixture must retire replaced regions");
  assert.ok(values("Test retained endpoints").some((v) => v > 10), "fixture must retain meaningful liquidity output");
});

test("potential BoS closes and updates the preceding iCHoCH section", async (t) => {
  const bars = makeVariedBars(1500);
  for (const name of ["Bullish_Liquidity_Lines_v2.pine", "Bullish_Scenarios_T2.pine"]) {
    await t.test(name, async () => {
      const context = await runPine(name, bars, (source) => source + `
int testBeforeId = independentChochBeforePotentialBosSectionId
int testPotentialId = activePotentialBosSectionId
float testEnd = na
float testStart = na
float testFinalized = na
float testDrawingEnd = na
if not na(testBeforeId) and not na(testPotentialId)
    LiquiditySection testBefore = array.get(liquiditySections, testBeforeId)
    LiquiditySection testPotential = array.get(liquiditySections, testPotentialId)
    testEnd := testBefore.endBar
    testStart := testPotential.startBar
    testFinalized := testBefore.liquidityFinalized ? 1 : 0
    testDrawingEnd := not na(testBefore.independentChochDrawing) ? line.get_x2(testBefore.independentChochDrawing) : na
plot(testEnd, "Test closed end")
plot(testStart, "Test potential start")
plot(testFinalized, "Test finalized")
plot(testDrawingEnd, "Test drawing end")
plot(not na(activeIndependentChochSectionId) and not na(testPotentialId) ? 1 : 0, "Test overlap")
`);
      const get = (plot) => context.plots[plot].data.map((v) => v.value);
      const ends = get("Test closed end"), starts = get("Test potential start"), finalized = get("Test finalized"), drawings = get("Test drawing end");
      assert.ok(ends.some(Number.isFinite), "fixture must close an iCHoCH");
      assert.ok(ends.some((v, i) => i > 0 && Number.isFinite(v) && Number.isFinite(ends[i - 1]) && v !== ends[i - 1]), "fixture must move the boundary");
      for (let i = 0; i < ends.length; i++) if (Number.isFinite(ends[i])) {
        assert.equal(ends[i], starts[i] - 1);
        assert.equal(finalized[i], 0);
        if (Number.isFinite(drawings[i])) assert.equal(drawings[i], ends[i]);
      }
      assert.ok(get("Test overlap").every((v) => v === 0));
    });
  }
});

for (const name of richScriptNames) test(`${name}: Level 1 matches neighboring alive pivots newest first`, async (t) => {
  for (const [label, lows, highs, expected] of [
    ["both pairs qualify", [10, 11, 12, 13], [20, 21, 22, 23], [[2, 3], [0, 1]]],
    ["failed newest pair skips its newer pivot", [10, 11, 12, 20], [15, 15, 15, 21], [[1, 2]]],
  ]) await t.test(label, async () => {
    const bars = makeBars(lows.map((low, i) => [low, highs[i], low, highs[i]]));
    const context = await runPine(name, bars, (source) => source + `
if barstate.islast
    array.clear(liquiditySections)
    array.clear(candidates)
    array.clear(activeBullishPivotIds)
    array.clear(historicalLiquidityLines)
    array.clear(formingLiquidityLines)
    for i = 0 to 3
        float level = low[bar_index - i]
        array.push(candidates, Pivot.new(createdBar = i, minLow = level, minLowBar = i, runningMin = level, runningMinBar = i, pivotLow = level, pivotBar = i, state = ALIVE, phase = NORMAL, confirmedBar = i, hunted = false))
        array.push(activeBullishPivotIds, i)
    int sectionId = f_addBosSection(0, false)
    f_rebuildLiquiditySection(sectionId)
    int pairCode = 0
    if array.size(historicalLiquidityLines) > 0
        for i = 0 to array.size(historicalLiquidityLines) - 1
            HistoricalLiquidityLine ln = array.get(historicalLiquidityLines, i)
            pairCode += (ln.olderPivotId * 4 + ln.newerPivotId + 1) * int(math.pow(16, i))
    plot(array.size(historicalLiquidityLines), "Test pair count")
    plot(pairCode, "Test pair code")
`);
    const last = (title) => context.plots[title].data.at(-1).value;
    assert.equal(last("Test pair count"), expected.length);
    assert.equal(last("Test pair code"), expected.reduce((sum, [a, b], i) => sum + (a * 4 + b + 1) * 16 ** i, 0));
  });
});

for (const name of richScriptNames) test(`${name}: resolved Type 1 connector uses the saved source and follows box retention`, async () => {
  const context = await runPine(name, makeBars([[10, 12, 9, 11], [11, 13, 10, 12], [12, 14, 11, 13]]), (source) =>
    enableType1(source).replace("int MAX_REGION_BOXES = 500", "int MAX_REGION_BOXES = 1") + `
if barstate.islast
    array.push(bullishScenarios, BullishScenario.new(state = 1, sourcePivotTime = 0, liquidityLevel = 9, sweepTime = 3600000, regionHigh = 13, regionLow = 10, region = na))
    f_drawResolvedScenarioRegions()
    line connector = array.get(scenarioRegionConnectors, 0)
    float x1 = line.get_x1(connector)
    float x2 = line.get_x2(connector)
    float y1 = line.get_y1(connector)
    float y2 = line.get_y2(connector)
    box replacement = box.new(left = time, top = high, right = time, bottom = low, xloc = xloc.bar_time)
    f_registerRegionBox(replacement)
    plot(x1, "Test connector x1")
    plot(x2, "Test connector x2")
    plot(y1, "Test connector y1")
    plot(y2, "Test connector y2")
    plot(array.size(scenarioRegionConnectors), "Test connectors retained")
`);
  const last = (title) => context.plots[title].data.at(-1).value;
  assert.equal(last("Test connector x1"), 0);
  assert.equal(last("Test connector x2"), 3600000);
  assert.equal(last("Test connector y1"), 9);
  assert.equal(last("Test connector y2"), 10);
  assert.equal(last("Test connectors retained"), 0);
});

for (const name of richScriptNames) test(`${name}: Type 1 scenario labels clear the event candle`, async () => {
  const context = await runPine(name, makeBars([[10, 12, 9, 11], [11, 20, 5, 12]]), (source) => source.replaceAll("syminfo.mintick", "0.01") + `
if barstate.islast
    label marker = label.new(bar_index, 10, "test")
    array.push(scenarioMarkers, marker)
    BullishScenario scenario = BullishScenario.new(marker = marker)
    f_setScenarioMarker(scenario, "rejected", color.red, false)
    float below = label.get_y(marker)
    f_setScenarioMarker(scenario, "confirmed", color.green, true)
    float above = label.get_y(marker)
    plot(below, "Test marker below")
    plot(above, "Test marker above")
`);
  assert.ok(context.plots["Test marker below"].data.at(-1).value <= 5, JSON.stringify(context.plots["Test marker below"].data));
  assert.ok(context.plots["Test marker above"].data.at(-1).value >= 20);
});

for (const name of richScriptNames) test(`${name}: pending or alive older pivots can match alive or dead newer pivots`, async (t) => {
  for (const [olderState, newerState, expected] of [
    ["PENDING", "ALIVE", 1], ["ALIVE", "ALIVE", 1],
    ["PENDING", "DEAD", 1], ["ALIVE", "DEAD", 1],
    ["DEAD", "ALIVE", 0], ["ALIVE", "PENDING", 0], ["ALIVE", "INVALID", 0],
  ]) await t.test(`${olderState} to ${newerState}`, async () => {
    const context = await runPine(name, makeBars([[10, 15, 9, 12], [11, 16, 10, 13], [12, 17, 11, 14]]), (source) => source + `
if barstate.islast
    array.clear(liquiditySections)
    array.clear(candidates)
    array.clear(activeBullishPivotIds)
    array.clear(deadBullishPivotIds)
    array.clear(historicalLiquidityLines)
    array.clear(formingLiquidityLines)
    array.push(candidates, Pivot.new(createdBar = 0, runningMin = 9, runningMinBar = 0, pivotLow = 9, pivotBar = 0, state = ${olderState}, hunted = false))
    array.push(candidates, Pivot.new(createdBar = 1, runningMin = 10, runningMinBar = 1, pivotLow = 10, pivotBar = 1, state = ${newerState}, hunted = ${newerState === "DEAD" ? "true" : "false"}))
    if ${olderState} == DEAD
        array.push(deadBullishPivotIds, 0)
    else
        array.push(activeBullishPivotIds, 0)
    if ${newerState} == DEAD
        array.push(deadBullishPivotIds, 1)
    else
        array.push(activeBullishPivotIds, 1)
    int sectionId = f_addBosSection(0, false)
    f_rebuildLiquiditySection(sectionId)
    plot(f_pairIsValid(0, 1) ? 1 : 0, "Test pair valid")
    plot(array.size(historicalLiquidityLines) + array.size(formingLiquidityLines), "Test pair records")
`);
    assert.equal(context.plots["Test pair valid"].data.at(-1).value, expected);
    assert.equal(context.plots["Test pair records"].data.at(-1).value, expected);
  });
});

for (const name of richScriptNames) test(`${name}: hunted representative stays eligible and triggers Level 2 rematching`, async () => {
  const context = await runPine(name, makeBars([[10, 15, 9, 12], [11, 16, 10, 13], [12, 17, 11, 14]]), (source) => source + `
if barstate.islast
    array.clear(liquiditySections)
    array.clear(candidates)
    array.clear(activeBullishPivotIds)
    array.clear(deadBullishPivotIds)
    array.clear(level2HistoricalLiquidityLines)
    array.clear(level2FormingLiquidityLines)
    array.push(candidates, Pivot.new(createdBar = 0, pivotLow = 9, pivotBar = 0, state = ALIVE, hunted = false))
    array.push(candidates, Pivot.new(createdBar = 1, pivotLow = 10, pivotBar = 1, state = ALIVE, hunted = false))
    array.push(activeBullishPivotIds, 0)
    array.push(activeBullishPivotIds, 1)
    array.push(liquiditySections, LiquiditySection.new(id = 0, startBar = 0, endBar = 0, active = false, representativeDirty = true))
    array.push(liquiditySections, LiquiditySection.new(id = 1, startBar = 1, endBar = 2, active = false, representativeDirty = true))
    bool firstChange = f_refreshLevel2Representatives()
    f_destroyPivot(1)
    bool deadChange = f_refreshLevel2Representatives()
    LiquiditySection newerSection = array.get(liquiditySections, 1)
    f_matchLevel2Representatives()
    plot(firstChange ? 1 : 0, "Test initial change")
    plot(deadChange ? 1 : 0, "Test dead change")
    plot(newerSection.representativePivotId, "Test representative")
    plot(array.size(deadBullishPivotIds), "Test dead registry")
    plot(array.size(level2HistoricalLiquidityLines) + array.size(level2FormingLiquidityLines), "Test level 2 pairs")
`);
  for (const [title, expected] of [["Test initial change", 1], ["Test dead change", 1], ["Test representative", 1], ["Test dead registry", 1], ["Test level 2 pairs", 1]]) {
    assert.equal(context.plots[title].data.at(-1).value, expected, title);
  }
});

for (const name of richScriptNames) test(`${name}: Type 1 scenarios are disabled by default and can be enabled`, async (t) => {
  for (const disabled of [true, false]) await t.test(disabled ? "default disabled" : "enabled", async () => {
    const context = await runPine(name, makeBars([[10, 12, 9, 11], [11, 12, 8, 10]]), (source) =>
      (disabled ? source : enableType1(source)) + `
if barstate.islast
    array.clear(historicalLiquidityLines)
    array.clear(level2HistoricalLiquidityLines)
    array.clear(bullishScenarios)
    array.push(historicalLiquidityLines, HistoricalLiquidityLine.new(sequenceNumber = 1, key = "flag-test-l1", level = 9))
    array.push(level2HistoricalLiquidityLines, HistoricalLiquidityLine.new(sequenceNumber = 1, key = "flag-test-l2", level = 9))
    f_openBullishScenarios(true)
    f_openLevel2BullishScenarios(true)
    plot(array.size(bullishScenarios), "Test flag scenario count")
    plot(array.size(historicalLiquidityLines) + array.size(level2HistoricalLiquidityLines), "Test flag source count")
`);
    assert.equal(context.plots["Test flag scenario count"].data.at(-1).value, disabled ? 0 : 2);
    assert.equal(context.plots["Test flag source count"].data.at(-1).value, 2);
  });
});
