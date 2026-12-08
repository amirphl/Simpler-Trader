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
    assert.match(source, /not section\.liquidityFinalized and section\.endBar < bar_index/);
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
      const context = await runPine(name, makeBars(bars), (source) => source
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

test("Type 1 regions and Type 2 zones share a bounded box budget without reviving evicted drawings", async () => {
  const context = await runPine("Bullish_Scenarios_T2.pine", makeBars(Array.from({length: 5}, () => [10, 11, 9, 10])), (source) =>
    source.replace("int MAX_REGION_BOXES = 500", "int MAX_REGION_BOXES = 2") + `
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
