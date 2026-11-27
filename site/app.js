// Same ONNX models as the Python app, run with onnxruntime-web.
ort.env.wasm.numThreads = 1;

const DISEASES = ["heart", "kidney", "retinopathy"];
const XRAY = { positive: "Pneumonia likely", negative: "No pneumonia detected" };
const sessions = {};
let schema, samples;

async function predictTabular(disease, values) {
  const x = Float32Array.from(values, v => (v === null || v === "" ? NaN : Number(v)));
  const out = await sessions[disease].run({ features: new ort.Tensor("float32", x, [1, x.length]) });
  return out.probabilities.data[1];
}

async function predictXray(pixels) {
  const s = sessions.pneumonia;
  const out = await s.run({ [s.inputNames[0]]: new ort.Tensor("float32", pixels, [1, 28, 28, 1]) });
  return out[s.outputNames[0]].data[0];
}

function toPixels(img) {
  const ctx = document.getElementById("canvas").getContext("2d", { willReadFrequently: true });
  ctx.clearRect(0, 0, 28, 28);
  ctx.drawImage(img, 0, 0, 28, 28);
  const rgba = ctx.getImageData(0, 0, 28, 28).data;
  const grey = new Float32Array(28 * 28);
  for (let i = 0; i < grey.length; i++) {
    const [r, g, b] = [rgba[4 * i], rgba[4 * i + 1], rgba[4 * i + 2]];
    grey[i] = (r * 19595 + g * 38470 + b * 7471 + 0x8000) >> 16; // same weights as PIL "L"
  }
  return grey;
}

async function loadImage(src) {
  const img = new Image();
  img.src = src;
  await img.decode();
  return img;
}

function showResult(el, prob, info) {
  const positive = prob >= 0.5;
  el.className = "result " + (positive ? "pos" : "neg");
  el.innerHTML = `<div class="verdict">${positive ? info.positive : info.negative}</div>
    <div class="small">Model probability: ${(prob * 100).toFixed(1)}%</div>
    <div class="bar"><span style="width:${(prob * 100).toFixed(1)}%"></span></div>`;
}

function field(f) {
  const label = document.createElement("label");
  label.textContent = f.label + (f.unit ? ` (${f.unit})` : "");
  let input;
  if (f.input === "select") {
    input = document.createElement("select");
    input.add(new Option("unknown", ""));
    f.options.forEach(o => input.add(new Option(o.label, o.value)));
  } else {
    input = document.createElement("input");
    input.type = "number";
    input.step = "any";
    input.placeholder = "unknown";
  }
  input.name = f.name;
  label.append(input);
  return label;
}

function fill(form, values) {
  [...form.elements].forEach((el, i) => {
    if (el.tagName === "SELECT") {
      const match = [...el.options].find(o => o.value !== "" && Math.abs(o.value - values[i]) < 1e-6);
      el.value = match ? match.value : "";
    } else {
      el.value = values[i];
    }
  });
}

function tabularCard(disease) {
  const info = schema[disease];
  const card = document.createElement("section");
  card.className = "card";
  card.id = "card-" + disease;
  card.innerHTML = `<div class="card-head"><span class="tag">${info.organ}</span><h2>${info.title}</h2></div>
    <div class="buttons"></div>
    <details><summary>Edit patient values (${info.features.length} fields)</summary><form class="fields"></form></details>
    <button class="primary">Predict</button>
    <div class="result"></div>`;
  const form = card.querySelector("form");
  const result = card.querySelector(".result");
  info.features.forEach(f => form.append(field(f)));
  const run = async () => {
    const values = [...form.elements].map(el => el.value);
    showResult(result, await predictTabular(disease, values), info);
  };
  samples[disease].forEach((s, i) => {
    const b = document.createElement("button");
    b.textContent = `Sample patient ${i + 1}`;
    b.onclick = () => { fill(form, s.features); run(); };
    card.querySelector(".buttons").append(b);
  });
  card.querySelector(".primary").onclick = run;
  form.onsubmit = e => { e.preventDefault(); run(); };
  return card;
}

function xrayCard() {
  const box = document.getElementById("xray-samples");
  const result = document.getElementById("result-pneumonia");
  samples.pneumonia.forEach((s, i) => {
    const b = document.createElement("button");
    b.innerHTML = `<img src="samples/${s.file}" alt="Sample chest X-ray ${i + 1}">Sample ${i + 1}`;
    b.onclick = async () => showResult(result, await predictXray(toPixels(await loadImage("samples/" + s.file))), XRAY);
    box.append(b);
  });
  document.getElementById("xray-file").onchange = async e => {
    const file = e.target.files[0];
    if (!file) return;
    const url = URL.createObjectURL(file);
    try {
      showResult(result, await predictXray(toPixels(await loadImage(url))), XRAY);
    } catch {
      result.className = "result";
      result.textContent = "Could not read that image.";
    } finally {
      URL.revokeObjectURL(url);
    }
  };
}

// used by the parity check: every sample through the browser models
async function runSamples() {
  const out = [];
  for (const d of DISEASES) {
    for (const s of samples[d]) out.push({ disease: d, prob: await predictTabular(d, s.features) });
  }
  for (const s of samples.pneumonia) {
    out.push({ disease: "pneumonia", file: s.file, prob: await predictXray(toPixels(await loadImage("samples/" + s.file))) });
  }
  return out;
}

async function main() {
  const status = document.getElementById("status");
  try {
    [schema, samples] = await Promise.all(["models/schema.json", "models/samples.json"]
      .map(u => fetch(u).then(r => r.json())));
    for (const d of [...DISEASES, "pneumonia"]) {
      sessions[d] = await ort.InferenceSession.create(`models/${d}.onnx`);
    }
    const cards = document.getElementById("cards");
    DISEASES.forEach(d => cards.append(tabularCard(d)));
    xrayCard();
    status.textContent = "Models loaded. Everything runs locally, nothing is uploaded.";
    window.VitalScan = { ready: true, runSamples };
  } catch (err) {
    status.textContent = "Could not load the models: " + err.message;
    console.error(err);
  }
}

main();
