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
    assert.match(source, /ambiguousLiquidityOutcome = input\.string\("Remove line"/);
    assert.match(source, /not section\.liquidityFinalized and section\.endBar < bar_index/);
    assert.match(source, /if level2RepresentativesChanged\s*\n\s*\/\/[\s\S]*?f_clearAllLevel2LiquidityLines\(\)\s*\n\s*f_matchLevel2Representatives\(\)/);
    assert.doesNotMatch(source, /f_removeLevel2LiquidityPairsUsingPivot/);
    assert.match(source, /f_bosSwingPasses/);
    assert.match(source, /math\.abs\(\(bosLevel \+ chochLevel\) \/ 2\.0\)/);
    assert.doesNotMatch(source, /TODO|FIXME/);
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
