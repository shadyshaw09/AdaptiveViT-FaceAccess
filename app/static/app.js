const tabs = document.querySelectorAll(".tab-btn");
const panels = document.querySelectorAll(".tab-panel");
tabs.forEach((btn) => {
  btn.addEventListener("click", () => {
    tabs.forEach((b) => b.classList.remove("active"));
    panels.forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
  });
});

let lastSampleFilename = null;
let lastUploadedFile = null;
let webcamStream = null;

const variantSelect = document.getElementById("variant-select");
const demoSamplesEl = document.getElementById("demo-samples");
const fileInput = document.getElementById("file-input");

async function loadDemoSamples() {
  const res = await fetch("/api/demo-samples");
  const samples = await res.json();
  demoSamplesEl.innerHTML = "";
  samples.forEach((s, idx) => {
    const card = document.createElement("div");
    card.className = "sample-card";
    card.innerHTML = `
      <img src="/api/demo-samples/${s.filename}" alt="${s.title}" />
      <div class="title">${s.title}</div>
      <div class="tag">${s.ground_truth.toUpperCase()}</div>
    `;
    card.addEventListener("click", () => {
      document.querySelectorAll(".sample-card").forEach((c) => c.classList.remove("selected"));
      card.classList.add("selected");
      lastSampleFilename = s.filename;
      lastUploadedFile = null;
      runAnalysis({ sampleFilename: s.filename });
    });
    demoSamplesEl.appendChild(card);
    if (idx === 0) {
      card.classList.add("selected");
      lastSampleFilename = s.filename;
    }
  });
  if (lastSampleFilename) {
    runAnalysis({ sampleFilename: lastSampleFilename });
  }
}

variantSelect.addEventListener("change", () => {
  if (lastUploadedFile) {
    runAnalysis({ file: lastUploadedFile });
  } else if (lastSampleFilename) {
    runAnalysis({ sampleFilename: lastSampleFilename });
  }
});

fileInput.addEventListener("change", (e) => {
  const file = e.target.files[0];
  if (!file) return;
  document.querySelectorAll(".sample-card").forEach((c) => c.classList.remove("selected"));
  lastUploadedFile = file;
  lastSampleFilename = null;
  runAnalysis({ file });
});

// Chrome Webcam integration
const webcamToggleBtn = document.getElementById("webcam-toggle-btn");
const webcamBox = document.getElementById("webcam-box");
const webcamVideo = document.getElementById("webcam-video");
const captureBtn = document.getElementById("capture-btn");
const webcamStopBtn = document.getElementById("webcam-stop-btn");
const webcamCanvas = document.getElementById("webcam-canvas");

webcamToggleBtn.addEventListener("click", async () => {
  try {
    webcamStream = await navigator.mediaDevices.getUserMedia({ video: { width: 480, height: 360 } });
    webcamVideo.srcObject = webcamStream;
    webcamBox.classList.remove("hidden");
  } catch (err) {
    alert("Could not access webcam in Chrome: " + err.message);
  }
});

function stopWebcam() {
  if (webcamStream) {
    webcamStream.getTracks().forEach((t) => t.stop());
    webcamStream = null;
  }
  webcamBox.classList.add("hidden");
}
webcamStopBtn.addEventListener("click", stopWebcam);

captureBtn.addEventListener("click", () => {
  if (!webcamStream) return;
  webcamCanvas.width = webcamVideo.videoWidth || 320;
  webcamCanvas.height = webcamVideo.videoHeight || 240;
  const ctx = webcamCanvas.getContext("2d");
  ctx.drawImage(webcamVideo, 0, 0, webcamCanvas.width, webcamCanvas.height);
  const dataUrl = webcamCanvas.toDataURL("image/png");
  runAnalysis({ imageBase64: dataUrl });
});

async function runAnalysis({ sampleFilename = null, file = null, imageBase64 = null }) {
  const fd = new FormData();
  fd.append("variant", variantSelect.value);
  if (sampleFilename) fd.append("sample_filename", sampleFilename);
  if (file) fd.append("file", file);
  if (imageBase64) fd.append("image_base64", imageBase64);

  const res = await fetch("/api/analyze", { method: "POST", body: fd });
  if (!res.ok) {
    const err = await res.json();
    alert("Analysis error: " + (err.detail || res.statusText));
    return;
  }
  const data = await res.json();
  renderDecision(data);
}

function renderDecision(data) {
  const p = data.primary;
  const banner = document.getElementById("verdict-banner");
  banner.className = "verdict-banner " + (p.access_granted ? "granted" : "rejected");
  banner.textContent = p.decision_label;

  document.getElementById("latency-badge").textContent = `${p.total_latency_ms.toFixed(2)} ms total`;
  document.getElementById("annotated-img").src = data.annotated_image;
  document.getElementById("fft-img").src = data.fft_preview;

  document.getElementById("stat-liveness").textContent = `${(p.liveness_probability * 100).toFixed(1)}%`;
  document.getElementById("stat-mask").textContent = p.mask_detected
    ? `Masked (${(p.lower_face_occlusion_ratio * 100).toFixed(0)}% occ)`
    : "Unmasked";
  document.getElementById("stat-exit").textContent = `Block ${p.exit_stage}`;
  document.getElementById("stat-timing").textContent = `${p.stage1_latency_ms.toFixed(1)} / ${p.stage2_latency_ms.toFixed(1)} ms`;

  const barsEl = document.getElementById("attack-bars");
  barsEl.innerHTML = "";
  const niceNames = {
    bonafide: "Bonafide (Live)",
    print_photo: "Print Photo Spoof",
    video_replay: "Video Replay Spoof",
    masked_spoof: "Masked Spoof",
  };
  Object.entries(p.attack_probabilities).forEach(([k, v]) => {
    const pct = (v * 100).toFixed(1);
    const row = document.createElement("div");
    row.className = "bar-row";
    row.innerHTML = `
      <span>${niceNames[k] || k}</span>
      <div class="bar-track"><div class="bar-fill" style="width:${pct}%"></div></div>
      <strong>${pct}%</strong>
    `;
    barsEl.appendChild(row);
  });

  const compareWrap = document.getElementById("compare-table-wrap");
  if (data.comparisons && data.comparisons.length > 1) {
    compareWrap.classList.remove("hidden");
    const tbody = document.querySelector("#compare-table tbody");
    tbody.innerHTML = "";
    data.comparisons.forEach((c) => {
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td><strong>${c.model_variant}</strong></td>
        <td style="color:${c.access_granted ? "#34d399" : "#f87171"}">${c.access_granted ? "GRANTED" : "REJECTED"}</td>
        <td>${(c.liveness_probability * 100).toFixed(1)}%</td>
        <td>${c.mask_detected ? "Masked" : "Clear"}</td>
        <td>Block ${c.exit_stage}</td>
        <td>${c.total_latency_ms.toFixed(2)} ms</td>
      `;
      tbody.appendChild(tr);
    });
  } else {
    compareWrap.classList.add("hidden");
  }
}

async function loadReport() {
  const res = await fetch("/api/report");
  if (!res.ok) return;
  const report = await res.json();
  document.getElementById("dataset-badge").textContent = `${report.dataset_summary.name} (${report.dataset_summary.test_samples} samples)`;

  const m = report.models;
  const dist = m.student_distilled;
  const teach = m.teacher;
  const quant = m.student_quantized;
  const speedup = (teach.cpu_latency_ms / Math.max(0.01, dist.cpu_latency_ms)).toFixed(2);
  const comp = (teach.parameters / Math.max(1, dist.parameters)).toFixed(1);

  const kpis = [
    { label: "Distilled Edge Spoof Rejection Rate", val: `${(dist.spoof_rejection_rate * 100).toFixed(2)}%`, sub: `Teacher: ${(teach.spoof_rejection_rate * 100).toFixed(2)}%` },
    { label: "Edge CPU Inference Speed", val: `${dist.cpu_latency_ms} ms`, sub: `${speedup}x faster (${dist.fps} FPS)` },
    { label: "Parameter Compression", val: `${comp}x`, sub: `${teach.parameters_k}K -> ${dist.parameters_k}K params` },
    { label: "INT8 Edge Footprint", val: `${quant.model_size_mb} MB`, sub: `SRR: ${(quant.spoof_rejection_rate * 100).toFixed(2)}%` },
  ];
  const kpiRow = document.getElementById("report-kpis");
  kpiRow.innerHTML = kpis.map((k) => `
    <div class="kpi-card">
      <div class="kpi-label">${k.label}</div>
      <div class="kpi-val">${k.val}</div>
      <div class="kpi-sub">${k.sub}</div>
    </div>
  `).join("");

  const tbody = document.querySelector("#report-table tbody");
  tbody.innerHTML = "";
  ["teacher", "student_baseline", "student_distilled", "student_quantized"].forEach((key) => {
    const r = m[key];
    if (!r) return;
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td><strong>${r.model_name}</strong></td>
      <td>${(r.overall_accuracy * 100).toFixed(2)}%</td>
      <td><strong>${(r.spoof_rejection_rate * 100).toFixed(2)}%</strong></td>
      <td>${((r.per_attack.print_photo?.rejection_rate || 0) * 100).toFixed(2)}%</td>
      <td>${((r.per_attack.video_replay?.rejection_rate || 0) * 100).toFixed(2)}%</td>
      <td>${((r.per_attack.masked_spoof?.rejection_rate || 0) * 100).toFixed(2)}%</td>
      <td>${(r.apcer * 100).toFixed(2)}%</td>
      <td>${(r.bpcer_unmasked * 100).toFixed(2)}% / ${(r.bpcer_masked * 100).toFixed(2)}%</td>
      <td>${r.parameters_k}K</td>
      <td>${r.model_size_mb} MB</td>
      <td>${r.cpu_latency_ms} ms</td>
      <td>${r.fps}</td>
    `;
    tbody.appendChild(tr);
  });
}

loadDemoSamples();
loadReport();
