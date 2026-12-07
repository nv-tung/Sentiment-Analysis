const LABEL_VI = { negative: "Tiêu cực", neutral: "Trung tính", positive: "Tích cực" };
const DEFAULTS = { tfidf: "raw_uni", bilstm: "E1", phobert: "segmented_sqrt_inv" };
const EXAMPLES = [
  "giọng nói của thầy truyền cảm , không gây cảm giác buồn ngủ .",
  "thầy nhiệt tình , nhưng dạy khó hiểu .",
  "gv day rat de hieu, nhiet tinh vs sv!!!",
  "phòng học nóng, máy chiếu hay bị hỏng",
  "môn học có 3 tín chỉ",
  "sự tận tình .",
];

const $ = (id) => document.getElementById(id);
let truth = null;        // nhãn thật khi câu lấy từ tập test
let truthText = null;

function fmtPct(p) { return (p * 100).toFixed(1) + "%"; }
function fmtF1(x) { return x.toFixed(4).replace(".", ","); }

function renderModels(status) {
  const box = $("model-list");
  box.innerHTML = "";
  for (const m of status.models) {
    const ready = m.configs.filter((c) => c.ready);
    const row = document.createElement("div");
    row.className = "model-row";
    const id = `use-${m.id}`;
    row.innerHTML = `
      <input type="checkbox" id="${id}" ${ready.length ? "checked" : "disabled"}>
      <label for="${id}"><span class="model-title">${m.name}</span> <span class="model-owner">${m.owner}</span></label>`;
    if (ready.length) {
      const sel = document.createElement("select");
      sel.id = `cfg-${m.id}`;
      sel.setAttribute("aria-label", `Cấu hình của ${m.name}`);
      for (const c of m.configs) {
        const opt = document.createElement("option");
        opt.value = c.id;
        opt.disabled = !c.ready;
        opt.textContent = `${c.label} (Macro-F1 ${fmtF1(c.macro_f1)})${c.ready ? "" : ", chưa có file"}`;
        if (c.id === DEFAULTS[m.id] && c.ready) opt.selected = true;
        sel.appendChild(opt);
      }
      if (sel.selectedOptions[0]?.disabled) sel.value = ready[0].id;
      row.appendChild(sel);
    } else {
      const p = document.createElement("p");
      p.className = "missing";
      const reason = m.configs[0].reason || "";
      p.textContent = reason.startsWith("FileNotFoundError")
        ? "Chưa có file mô hình trên máy chủ."
        : `Lỗi khi nạp mô hình: ${reason}`;
      row.appendChild(p);
    }
    box.appendChild(row);
  }
  const seg = status.segmenter.ready ? "VnCoreNLP sẵn sàng" : "VnCoreNLP chưa chạy được, câu sẽ không được tách từ";
  $("status-line").textContent = `Máy chủ khởi động trong ${status.load_seconds} giây. ${seg}.`;
}

function selections() {
  const out = [];
  for (const m of ["tfidf", "bilstm", "phobert"]) {
    const use = $(`use-${m}`);
    const cfg = $(`cfg-${m}`);
    if (use && use.checked && cfg) out.push({ model: m, config: cfg.value });
  }
  return out;
}

function tokensHtml(text) {
  if (!text) return "";
  return text.split(" ").map((t) => {
    const compound = t.includes("_") && t.replace(/_/g, "").length > 0;
    const shown = escapeHtml(compound ? t.replace(/_/g, " ") : t);
    return `<span class="tok${compound ? " compound" : ""}" title="${escapeHtml(t)}">${shown}</span>`;
  }).join("");
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function renderResult(r) {
  const div = document.createElement("article");
  div.className = "result";
  const usedText = r.column === "segmented" ? "câu đã tách từ" : "câu đã làm sạch (không tách từ)";
  if (!r.ready) {
    div.innerHTML = `
      <div class="result-top"><div>
        <h3 class="result-name">${escapeHtml(r.model_name)}</h3>
        <p class="result-meta">${escapeHtml(r.config_label)}</p>
      </div></div>
      <p class="unavailable">Cấu hình này chưa chạy được: ${escapeHtml(r.reason)}</p>`;
    return div;
  }
  let mark = "";
  if (truth) {
    mark = r.label === truth
      ? `<span class="mark ok">Đúng nhãn thật</span>`
      : `<span class="mark bad">Sai nhãn thật</span>`;
  }
  const [n, u, p] = r.probs;
  const oov = r.unknown_tokens && r.unknown_tokens.length
    ? `<p class="oov">Từ BiLSTM chưa gặp khi học (coi là “không biết”): ${r.unknown_tokens.map(escapeHtml).join(", ")}</p>`
    : "";
  div.innerHTML = `
    <div class="result-top">
      <div>
        <h3 class="result-name">${escapeHtml(r.model_name)} <span class="model-owner">${escapeHtml(r.owner)}</span></h3>
        <p class="result-meta">${escapeHtml(r.config_label)}. Đầu vào: ${usedText}. Macro-F1 trên test: ${fmtF1(r.test_macro_f1)}${r.report_macro_f1 ? ` (báo cáo: ${fmtF1(r.report_macro_f1)}, lần huấn luyện trước)` : ""}. Chạy trong ${r.ms} ms.</p>
      </div>
      <div><span class="label-pill ${r.label}">${LABEL_VI[r.label]}</span>${mark}</div>
    </div>
    <div class="ribbon" role="img" aria-label="Tiêu cực ${fmtPct(n)}, trung tính ${fmtPct(u)}, tích cực ${fmtPct(p)}">
      <span class="negative" style="width:0"></span><span class="neutral" style="width:0"></span><span class="positive" style="width:0"></span>
    </div>
    <div class="probs">
      <span class="prob-neg">Tiêu cực <b>${fmtPct(n)}</b></span>
      <span class="prob-neu">Trung tính <b>${fmtPct(u)}</b></span>
      <span class="prob-pos">Tích cực <b>${fmtPct(p)}</b></span>
    </div>${oov}`;
  requestAnimationFrame(() => {
    const spans = div.querySelectorAll(".ribbon span");
    [n, u, p].forEach((v, i) => { spans[i].style.width = (v * 100).toFixed(2) + "%"; });
  });
  return div;
}

function renderAgreement(results) {
  const ok = results.filter((r) => r.ready);
  const el = $("agreement");
  if (ok.length < 2) { el.hidden = true; return; }
  const labels = new Set(ok.map((r) => r.label));
  if (labels.size === 1) {
    el.textContent = `Cả ${ok.length} mô hình cùng chấm là ${LABEL_VI[ok[0].label].toLowerCase()}.`;
  } else {
    const parts = ok.map((r) => `${r.model_name.split(" ")[0]}: ${LABEL_VI[r.label].toLowerCase()}`);
    el.textContent = `Các mô hình không thống nhất (${parts.join("; ")}).`;
  }
  el.hidden = false;
}

async function run() {
  const text = $("text").value.trim();
  const err = $("error");
  err.hidden = true;
  if (!text) { err.textContent = "Hãy nhập một câu nhận xét."; err.hidden = false; return; }
  const sels = selections();
  if (!sels.length) { err.textContent = "Hãy chọn ít nhất một mô hình."; err.hidden = false; return; }
  if (truthText !== null && text !== truthText) { truth = null; truthText = null; $("truth").hidden = true; }

  const btn = $("run-btn");
  btn.disabled = true;
  btn.textContent = "Đang chấm...";
  try {
    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, selections: sels, remove_accents: $("accents").checked }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Máy chủ trả lỗi.");

    const pl = data.pipeline;
    $("empty").hidden = true;
    $("pipeline").hidden = false;
    $("p-input").textContent = pl.accents_removed ? `${pl.input} (đã bỏ dấu)` : pl.input;
    $("p-clean").textContent = pl.clean || "(trống sau khi làm sạch)";
    $("p-seg").innerHTML = data.segmenter_ready
      ? tokensHtml(pl.segmented)
      : `<span class="warn">VnCoreNLP chưa chạy được nên câu giữ nguyên, không tách từ.</span>`;

    const box = $("results");
    box.innerHTML = "";
    data.results.forEach((r) => box.appendChild(renderResult(r)));
    renderAgreement(data.results);
    if (window.matchMedia("(max-width: 880px)").matches) {
      $("verdict-title").scrollIntoView({ behavior: "smooth", block: "start" });
    }
  } catch (e) {
    err.textContent = `Không chấm được câu này: ${e.message}`;
    err.hidden = false;
  } finally {
    btn.disabled = false;
    btn.textContent = "Chấm câu này";
  }
}

async function randomExample() {
  const res = await fetch("/api/random");
  const ex = await res.json();
  $("text").value = ex.sentence;
  updateCounter();
  truth = ex.label;
  truthText = ex.sentence;
  const t = $("truth");
  t.textContent = `Câu ${ex.id}, nhãn thật: ${LABEL_VI[ex.label]}`;
  t.hidden = false;
  run();
}

function updateCounter() { $("counter").textContent = `${$("text").value.length} / 1000 ký tự`; }

async function init() {
  const list = $("example-list");
  for (const ex of EXAMPLES) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "chip";
    b.textContent = ex;
    b.addEventListener("click", () => {
      $("text").value = ex; updateCounter();
      truth = null; truthText = null; $("truth").hidden = true;
      run();
    });
    list.appendChild(b);
  }
  $("run-btn").addEventListener("click", run);
  $("random-btn").addEventListener("click", randomExample);
  $("text").addEventListener("input", updateCounter);
  $("text").addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) run(); });
  try {
    const res = await fetch("/api/status");
    renderModels(await res.json());
  } catch (e) {
    $("error").textContent = "Không kết nối được máy chủ. Hãy tải lại trang.";
    $("error").hidden = false;
  }
}

init();
