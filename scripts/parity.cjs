// Serves site/ under /VitalScan/ (models/ mapped in, like the Pages workflow), runs every
// sample through the browser models and compares with the Python onnxruntime results.
// Usage: NODE_PATH=<dir with playwright>/node_modules node scripts/parity.cjs
const http = require("http");
const fs = require("fs");
const path = require("path");
const { chromium } = require("playwright");

const ROOT = path.resolve(__dirname, "..");
const PORT = 8231;
const TYPES = { ".html": "text/html", ".js": "text/javascript", ".css": "text/css",
  ".json": "application/json", ".png": "image/png", ".onnx": "application/octet-stream" };

const server = http.createServer((req, res) => {
  const url = decodeURIComponent(req.url.split("?")[0]);
  if (!url.startsWith("/VitalScan/")) { res.writeHead(404); return res.end(); }
  let rel = url.slice("/VitalScan/".length) || "index.html";
  const file = rel.startsWith("models/") ? path.join(ROOT, rel) : path.join(ROOT, "site", rel);
  if (!file.startsWith(ROOT) || !fs.existsSync(file)) { res.writeHead(404); return res.end(); }
  res.writeHead(200, { "Content-Type": TYPES[path.extname(file)] || "application/octet-stream" });
  fs.createReadStream(file).pipe(res);
});

(async () => {
  await new Promise(r => server.listen(PORT, r));
  const browser = await chromium.launch();
  let failed = 0;
  try {
    const page = await browser.newPage({ viewport: { width: 1100, height: 900 } });
    await page.goto(`http://localhost:${PORT}/VitalScan/`);
    await page.waitForFunction(() => window.VitalScan && window.VitalScan.ready, null, { timeout: 60000 });
    const browserProbs = await page.evaluate(() => window.VitalScan.runSamples());

    const expected = JSON.parse(fs.readFileSync(path.join(ROOT, "models", "samples.json"), "utf8"));
    const py = [];
    for (const d of ["heart", "kidney", "retinopathy", "pneumonia"]) expected[d].forEach(s => py.push({ disease: d, prob: s.prob }));
    browserProbs.forEach((b, i) => {
      const diff = Math.abs(b.prob - py[i].prob);
      const same = (b.prob >= 0.5) === (py[i].prob >= 0.5) && diff < 1e-4;
      if (!same) failed++;
      console.log(`${same ? "ok  " : "FAIL"} ${b.disease.padEnd(12)} browser=${b.prob.toFixed(6)} python=${py[i].prob.toFixed(6)} diff=${diff.toExponential(1)}`);
    });
    console.log(`${browserProbs.length - failed}/${browserProbs.length} samples match`);

    // click a sample in each card for the README screenshot
    for (const id of ["heart", "kidney", "retinopathy"]) await page.click(`#card-${id} .buttons button`);
    await page.click("#xray-samples button");
    await page.waitForSelector("#result-pneumonia .verdict");
    await page.screenshot({ path: path.join(ROOT, "docs", "screenshots", "demo.png"), fullPage: true });
  } finally {
    await browser.close();
    server.close();
  }
  process.exit(failed ? 1 : 0);
})();
