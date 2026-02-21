/* ═══════════════════════════════════════════════════════════
   MediVision AI v2.0 — Frontend Application
   ═══════════════════════════════════════════════════════════ */

(function () {
  'use strict';

  // ─── DOM Cache ───────────────────────────────────────────
  const $ = (s) => document.querySelector(s);
  const $$ = (s) => document.querySelectorAll(s);

  const DOM = {
    // Nav
    navbar:         $('#navbar'),
    navLinks:       $$('.nav-link'),
    mobileLinks:    $$('.mobile-nav-link'),
    mobileMenuBtn:  $('#mobileMenuBtn'),
    mobileNav:      $('#mobileNav'),
    statusDot:      $('#statusDot'),
    statusText:     $('#statusText'),

    // Sections
    sections:       $$('.section'),

    // Diagnose
    dropZone:       $('#dropZone'),
    dropContent:    $('#dropContent'),
    dropPreview:    $('#dropPreview'),
    previewImg:     $('#previewImg'),
    previewInfo:    $('#previewInfo'),
    fileInput:      $('#fileInput'),
    browseBtn:      $('#browseBtn'),
    removeImgBtn:   $('#removeImgBtn'),
    analyzeBtn:     $('#analyzeBtn'),
    loaderBox:      $('#loaderBox'),
    resultsSide:    $('#resultsSide'),
    resultsEmpty:   $('#resultsEmpty'),
    resultsFilled:  $('#resultsFilled'),
    diagBadge:      $('#diagBadge'),
    diagIcon:       $('#diagIcon'),
    diagLabel:      $('#diagLabel'),
    diagSeverity:   $('#diagSeverity'),
    ringFill:       $('#ringFill'),
    ringVal:        $('#ringVal'),
    probNormal:     $('#probNormal'),
    probPneumonia:  $('#probPneumonia'),
    barNormal:      $('#barNormal'),
    barPneumonia:   $('#barPneumonia'),
    recText:        $('#recText'),
    newAnalysisBtn: $('#newAnalysisBtn'),
    ls1: $('#ls1'), ls2: $('#ls2'), ls3: $('#ls3'),

    // History
    historyList:    $('#historyList'),
    historyEmpty:   $('#historyEmpty'),
    clearHistoryBtn:$('#clearHistoryBtn'),
    hsTotal:        $('#hsTotal'),
    hsNormal:       $('#hsNormal'),
    hsPneumonia:    $('#hsPneumonia'),

    // Particle
    canvas:         $('#particleCanvas'),
  };

  let selectedFile = null;
  let lastResult = null;

  // ═══════════════════════════════════════════════════════════
  // PARTICLES
  // ═══════════════════════════════════════════════════════════
  function initParticles() {
    const c = DOM.canvas;
    if (!c) return;
    const ctx = c.getContext('2d');
    let particles = [];
    const count = Math.min(60, Math.floor(window.innerWidth / 22));

    function resize() {
      c.width = window.innerWidth;
      c.height = window.innerHeight;
    }
    resize();
    window.addEventListener('resize', resize);

    class P {
      constructor() { this.reset(); }
      reset() {
        this.x = Math.random() * c.width;
        this.y = Math.random() * c.height;
        this.r = Math.random() * 1.5 + 0.4;
        this.vx = (Math.random() - 0.5) * 0.35;
        this.vy = (Math.random() - 0.5) * 0.35;
        this.a = Math.random() * 0.35 + 0.05;
      }
      update() {
        this.x += this.vx;
        this.y += this.vy;
        if (this.x < -5 || this.x > c.width + 5) this.vx *= -1;
        if (this.y < -5 || this.y > c.height + 5) this.vy *= -1;
      }
      draw() {
        ctx.beginPath();
        ctx.arc(this.x, this.y, this.r, 0, Math.PI * 2);
        ctx.fillStyle = `rgba(234,179,8,${this.a})`;
        ctx.fill();
      }
    }

    for (let i = 0; i < count; i++) particles.push(new P());

    function loop() {
      ctx.clearRect(0, 0, c.width, c.height);
      for (const p of particles) { p.update(); p.draw(); }

      // draw lines
      for (let i = 0; i < particles.length; i++) {
        for (let j = i + 1; j < particles.length; j++) {
          const dx = particles[i].x - particles[j].x;
          const dy = particles[i].y - particles[j].y;
          const d = Math.sqrt(dx * dx + dy * dy);
          if (d < 140) {
            ctx.beginPath();
            ctx.moveTo(particles[i].x, particles[i].y);
            ctx.lineTo(particles[j].x, particles[j].y);
            ctx.strokeStyle = `rgba(234,179,8,${0.06 * (1 - d / 140)})`;
            ctx.lineWidth = 0.5;
            ctx.stroke();
          }
        }
      }
      requestAnimationFrame(loop);
    }
    loop();
  }

  // ═══════════════════════════════════════════════════════════
  // NAVIGATION
  // ═══════════════════════════════════════════════════════════
  window.navigateTo = function (id) {
    DOM.sections.forEach(s => s.classList.remove('active'));
    const target = document.getElementById(id);
    if (target) target.classList.add('active');

    DOM.navLinks.forEach(l => {
      l.classList.toggle('active', l.dataset.section === id);
    });
    DOM.mobileLinks.forEach(l => {
      l.classList.toggle('active', l.dataset.section === id);
    });

    // close mobile
    DOM.mobileNav.classList.remove('show');
    DOM.mobileMenuBtn.classList.remove('open');

    window.scrollTo({ top: 0, behavior: 'smooth' });

    // lazy init
    if (id === 'history') loadHistory();
    if (id === 'metrics') initCharts();
  };

  // Desktop nav links
  DOM.navLinks.forEach(link => {
    link.addEventListener('click', e => {
      e.preventDefault();
      navigateTo(link.dataset.section);
    });
  });

  // Mobile nav
  DOM.mobileMenuBtn.addEventListener('click', () => {
    DOM.mobileMenuBtn.classList.toggle('open');
    DOM.mobileNav.classList.toggle('show');
  });
  DOM.mobileLinks.forEach(link => {
    link.addEventListener('click', e => {
      e.preventDefault();
      navigateTo(link.dataset.section);
    });
  });

  // Navbar scroll shadow
  window.addEventListener('scroll', () => {
    DOM.navbar.classList.toggle('scrolled', window.scrollY > 10);
  });

  // ═══════════════════════════════════════════════════════════
  // HEALTH CHECK
  // ═══════════════════════════════════════════════════════════
  async function checkHealth() {
    try {
      const res = await fetch('/api/health', { signal: AbortSignal.timeout(5000) });
      const data = await res.json();
      const ok = data.status === 'healthy';
      DOM.statusDot.className = 'status-dot ' + (ok ? 'on' : 'off');
      DOM.statusText.textContent = ok ? (data.model_loaded ? 'Model Ready' : 'No Model') : 'Offline';
    } catch {
      DOM.statusDot.className = 'status-dot off';
      DOM.statusText.textContent = 'Offline';
    }
  }
  checkHealth();
  setInterval(checkHealth, 30000);

  // ═══════════════════════════════════════════════════════════
  // FILE UPLOAD / DRAG-DROP
  // ═══════════════════════════════════════════════════════════
  const ALLOWED = ['image/png', 'image/jpeg', 'image/bmp'];
  const MAX_SIZE = 16 * 1024 * 1024;

  DOM.browseBtn.addEventListener('click', e => { e.stopPropagation(); DOM.fileInput.click(); });
  DOM.dropZone.addEventListener('click', () => DOM.fileInput.click());
  DOM.fileInput.addEventListener('change', e => { if (e.target.files[0]) handleFile(e.target.files[0]); });
  DOM.removeImgBtn.addEventListener('click', e => { e.stopPropagation(); clearUpload(); });

  // Drag events
  ['dragenter', 'dragover'].forEach(ev => DOM.dropZone.addEventListener(ev, e => {
    e.preventDefault(); DOM.dropZone.classList.add('dragover');
  }));
  ['dragleave', 'drop'].forEach(ev => DOM.dropZone.addEventListener(ev, e => {
    e.preventDefault(); DOM.dropZone.classList.remove('dragover');
  }));
  DOM.dropZone.addEventListener('drop', e => {
    const f = e.dataTransfer.files[0];
    if (f) handleFile(f);
  });

  function handleFile(file) {
    if (!ALLOWED.includes(file.type)) {
      showNotification('Unsupported format. Use PNG, JPG, or BMP.', 'error');
      return;
    }
    if (file.size > MAX_SIZE) {
      showNotification('File too large. Maximum 16 MB.', 'error');
      return;
    }
    selectedFile = file;
    const reader = new FileReader();
    reader.onload = (e) => {
      DOM.previewImg.src = e.target.result;
      DOM.previewInfo.textContent = `${file.name}  ·  ${formatSize(file.size)}`;
      DOM.dropContent.style.display = 'none';
      DOM.dropPreview.style.display = 'flex';
      DOM.analyzeBtn.disabled = false;
    };
    reader.readAsDataURL(file);
  }

  function clearUpload() {
    selectedFile = null;
    DOM.fileInput.value = '';
    DOM.previewImg.src = '';
    DOM.dropContent.style.display = 'flex';
    DOM.dropPreview.style.display = 'none';
    DOM.analyzeBtn.disabled = true;
  }

  function formatSize(b) {
    if (b < 1024) return b + ' B';
    if (b < 1024 * 1024) return (b / 1024).toFixed(1) + ' KB';
    return (b / (1024 * 1024)).toFixed(1) + ' MB';
  }

  // ═══════════════════════════════════════════════════════════
  // ANALYZE
  // ═══════════════════════════════════════════════════════════
  DOM.analyzeBtn.addEventListener('click', analyze);
  DOM.newAnalysisBtn.addEventListener('click', () => {
    clearUpload();
    DOM.resultsFilled.style.display = 'none';
    DOM.resultsEmpty.style.display = '';
  });

  async function analyze() {
    if (!selectedFile) return;
    // show loader
    DOM.analyzeBtn.disabled = true;
    DOM.loaderBox.style.display = 'flex';
    DOM.dropZone.style.display = 'none';
    DOM.resultsEmpty.style.display = 'none';
    DOM.resultsFilled.style.display = 'none';

    animateSteps();

    const form = new FormData();
    form.append('file', selectedFile);

    try {
      const res = await fetch('/api/predict', { method: 'POST', body: form });
      if (!res.ok) {
        const err = await res.json().catch(() => null);
        throw new Error(err?.error || `Server error ${res.status}`);
      }
      const data = await res.json();
      lastResult = data;
      showResults(data);
    } catch (err) {
      showNotification(err.message || 'Analysis failed', 'error');
      DOM.dropZone.style.display = '';
      DOM.resultsEmpty.style.display = '';
    } finally {
      DOM.loaderBox.style.display = 'none';
      DOM.dropZone.style.display = '';
      DOM.analyzeBtn.disabled = false;
    }
  }

  function animateSteps() {
    const steps = [DOM.ls1, DOM.ls2, DOM.ls3];
    steps.forEach(s => { s.className = 'lstep'; });
    steps[0].classList.add('active');
    setTimeout(() => { steps[0].classList.remove('active'); steps[0].classList.add('done'); steps[1].classList.add('active'); }, 600);
    setTimeout(() => { steps[1].classList.remove('active'); steps[1].classList.add('done'); steps[2].classList.add('active'); }, 1400);
  }

  // ═══════════════════════════════════════════════════════════
  // SHOW RESULTS
  // ═══════════════════════════════════════════════════════════
  function showResults(d) {
    const isPneumonia = d.prediction === 'PNEUMONIA';
    const conf = d.confidence;
    const cls = isPneumonia ? 'pneumonia' : 'normal';

    // Badge
    DOM.diagBadge.className = 'diag-badge ' + cls;
    DOM.diagIcon.innerHTML = isPneumonia
      ? '<i class="fas fa-triangle-exclamation"></i>'
      : '<i class="fas fa-circle-check"></i>';
    DOM.diagLabel.textContent = d.prediction;
    DOM.diagSeverity.textContent = d.severity || (isPneumonia ? 'Requires medical attention' : 'No pneumonia detected');

    // Confidence ring
    const circ = 327;
    const offset = circ - (circ * conf / 100);
    DOM.ringFill.style.strokeDashoffset = offset;
    DOM.ringFill.style.stroke = isPneumonia ? 'var(--red)' : 'var(--green)';
    animateCounter(DOM.ringVal, 0, conf, 900, '%');

    // Probability bars
    const nProb = d.probabilities?.NORMAL ?? (100 - conf);
    const pProb = d.probabilities?.PNEUMONIA ?? conf;
    DOM.probNormal.textContent = nProb.toFixed(1) + '%';
    DOM.probPneumonia.textContent = pProb.toFixed(1) + '%';
    setTimeout(() => {
      DOM.barNormal.style.width = nProb + '%';
      DOM.barPneumonia.style.width = pProb + '%';
    }, 100);

    // Recommendation
    DOM.recText.textContent = d.recommendation || (isPneumonia
      ? 'Possible pneumonia detected. Consult a radiologist for confirmation and follow-up.'
      : 'No signs of pneumonia. Maintain regular check-ups.');

    DOM.resultsEmpty.style.display = 'none';
    DOM.resultsFilled.style.display = 'flex';
  }

  function animateCounter(el, from, to, duration, suffix) {
    const start = performance.now();
    function tick(now) {
      const p = Math.min((now - start) / duration, 1);
      el.textContent = Math.round(from + (to - from) * p) + (suffix || '');
      if (p < 1) requestAnimationFrame(tick);
    }
    requestAnimationFrame(tick);
  }

  // ═══════════════════════════════════════════════════════════
  // HISTORY
  // ═══════════════════════════════════════════════════════════
  async function loadHistory() {
    try {
      const res = await fetch('/api/history');
      const data = await res.json();
      renderHistory(data.history || []);
      updateHistoryStats(data.history || []);
    } catch {
      DOM.historyEmpty.textContent = 'Failed to load history.';
    }
  }

  function renderHistory(list) {
    // Clear old items (keep empty placeholder)
    DOM.historyList.querySelectorAll('.history-item').forEach(el => el.remove());

    if (!list.length) {
      DOM.historyEmpty.style.display = '';
      return;
    }
    DOM.historyEmpty.style.display = 'none';

    list.forEach(item => {
      const isPneumonia = (item.prediction || '').toUpperCase() === 'PNEUMONIA';
      const cls = isPneumonia ? 'pneumonia' : 'normal';
      const icon = isPneumonia ? 'fa-triangle-exclamation' : 'fa-circle-check';
      const conf = (item.confidence ?? 0).toFixed(1);
      const time = item.timestamp ? new Date(item.timestamp).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }) : '';

      const div = document.createElement('div');
      div.className = 'history-item';
      div.innerHTML = `
        <div class="hi-icon ${cls}"><i class="fas ${icon}"></i></div>
        <div class="hi-text">
          <h4>${item.filename || 'X-Ray'}</h4>
          <p>${item.prediction || '—'} · ${item.severity || ''}</p>
        </div>
        <span class="hi-conf ${cls}">${conf}%</span>
        <span class="hi-time">${time}</span>`;
      DOM.historyList.appendChild(div);
    });
  }

  function updateHistoryStats(list) {
    const total = list.length;
    const normal = list.filter(i => (i.prediction || '').toUpperCase() === 'NORMAL').length;
    const pne = total - normal;
    DOM.hsTotal.textContent = total;
    DOM.hsNormal.textContent = normal;
    DOM.hsPneumonia.textContent = pne;
  }

  DOM.clearHistoryBtn.addEventListener('click', async () => {
    try {
      await fetch('/api/history/clear', { method: 'POST' });
      renderHistory([]);
      updateHistoryStats([]);
      showNotification('History cleared', 'info');
    } catch { /* ignore */ }
  });

  // ═══════════════════════════════════════════════════════════
  // CHARTS (lazy init)
  // ═══════════════════════════════════════════════════════════
  let chartsReady = false;

  function initCharts() {
    if (chartsReady) return;
    chartsReady = true;

    // Common Chart.js dark defaults
    Chart.defaults.color = '#a8a89a';
    Chart.defaults.borderColor = 'rgba(234,179,8,0.06)';
    Chart.defaults.font.family = "'Inter', sans-serif";

    // Distribution doughnut
    const distCtx = document.getElementById('distChart');
    if (distCtx) {
      new Chart(distCtx, {
        type: 'doughnut',
        data: {
          labels: ['Normal', 'Pneumonia'],
          datasets: [{
            data: [1575, 4281],
            backgroundColor: ['rgba(16,185,129,0.7)', 'rgba(239,68,68,0.7)'],
            borderColor: ['rgba(16,185,129,1)', 'rgba(239,68,68,1)'],
            borderWidth: 2,
            hoverOffset: 8,
          }]
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: {
            legend: { position: 'bottom', labels: { padding: 20, usePointStyle: true, pointStyleWidth: 10 } },
            tooltip: { backgroundColor: '#1a1a16', titleColor: '#f5f5f0', bodyColor: '#a8a89a', borderColor: 'rgba(234,179,8,0.15)', borderWidth: 1 }
          },
          cutout: '62%',
        }
      });
    }

    // Metrics bar chart
    const metricsCtx = document.getElementById('metricsChart');
    if (metricsCtx) {
      new Chart(metricsCtx, {
        type: 'bar',
        data: {
          labels: ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC'],
          datasets: [{
            label: 'Score',
            data: [94, 92, 95, 93.5, 96],
            backgroundColor: [
              'rgba(234,179,8,0.6)',
              'rgba(245,158,11,0.6)',
              'rgba(16,185,129,0.6)',
              'rgba(251,191,36,0.6)',
              'rgba(202,138,4,0.6)',
            ],
            borderColor: [
              'rgba(234,179,8,1)',
              'rgba(245,158,11,1)',
              'rgba(16,185,129,1)',
              'rgba(251,191,36,1)',
              'rgba(202,138,4,1)',
            ],
            borderWidth: 1,
            borderRadius: 6,
            maxBarThickness: 50,
          }]
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          scales: {
            y: { beginAtZero: true, max: 100, grid: { color: 'rgba(234,179,8,0.04)' } },
            x: { grid: { display: false } }
          },
          plugins: {
            legend: { display: false },
            tooltip: { backgroundColor: '#1a1a16', titleColor: '#f5f5f0', bodyColor: '#a8a89a', borderColor: 'rgba(234,179,8,0.15)', borderWidth: 1 }
          }
        }
      });
    }
  }

  // ═══════════════════════════════════════════════════════════
  // DOWNLOAD REPORT
  // ═══════════════════════════════════════════════════════════
  window.downloadReport = function () {
    if (!lastResult) { showNotification('No results to download', 'error'); return; }
    const d = lastResult;
    const { jsPDF } = window.jspdf;
    const doc = new jsPDF();
    const isPneumonia = d.prediction === 'PNEUMONIA';

    // Colors
    const gold = [234, 179, 8];
    const dark = [18, 18, 16];
    const gray = [100, 100, 94];
    const green = [16, 185, 129];
    const red = [239, 68, 68];
    const resultColor = isPneumonia ? red : green;

    // Header bar
    doc.setFillColor(...gold);
    doc.rect(0, 0, 210, 32, 'F');
    doc.setTextColor(...dark);
    doc.setFontSize(20);
    doc.setFont('helvetica', 'bold');
    doc.text('MEDIVISION AI', 14, 15);
    doc.setFontSize(9);
    doc.setFont('helvetica', 'normal');
    doc.text('AI-Powered Chest X-Ray Pneumonia Detection Report', 14, 23);
    doc.setFontSize(8);
    doc.text(`Generated: ${new Date().toLocaleString()}`, 210 - 14, 23, { align: 'right' });

    let y = 44;

    // Diagnosis section
    doc.setFillColor(...resultColor);
    doc.roundedRect(14, y, 182, 28, 3, 3, 'F');
    doc.setTextColor(255, 255, 255);
    doc.setFontSize(14);
    doc.setFont('helvetica', 'bold');
    doc.text(`Diagnosis: ${d.prediction}`, 22, y + 12);
    doc.setFontSize(10);
    doc.setFont('helvetica', 'normal');
    doc.text(`Confidence: ${d.confidence?.toFixed(1)}%  |  Severity: ${d.severity || 'N/A'}`, 22, y + 22);
    y += 40;

    // Section header helper
    function sectionHead(label) {
      doc.setFillColor(...gold);
      doc.rect(14, y, 4, 10, 'F');
      doc.setTextColor(...dark);
      doc.setFontSize(12);
      doc.setFont('helvetica', 'bold');
      doc.text(label, 22, y + 8);
      doc.setDrawColor(200, 200, 190);
      doc.line(14, y + 13, 196, y + 13);
      y += 18;
    }

    // Probabilities
    sectionHead('Probability Breakdown');
    doc.setFont('helvetica', 'normal');
    doc.setFontSize(10);
    doc.setTextColor(60, 60, 55);
    const nProb = (d.probabilities?.NORMAL ?? 0).toFixed(2);
    const pProb = (d.probabilities?.PNEUMONIA ?? 0).toFixed(2);

    // Normal bar
    doc.text('Normal', 14, y + 5);
    doc.text(`${nProb}%`, 186, y + 5, { align: 'right' });
    doc.setFillColor(220, 220, 215);
    doc.roundedRect(14, y + 8, 182, 6, 2, 2, 'F');
    doc.setFillColor(...green);
    doc.roundedRect(14, y + 8, Math.max(1, 182 * nProb / 100), 6, 2, 2, 'F');
    y += 20;

    // Pneumonia bar
    doc.text('Pneumonia', 14, y + 5);
    doc.text(`${pProb}%`, 186, y + 5, { align: 'right' });
    doc.setFillColor(220, 220, 215);
    doc.roundedRect(14, y + 8, 182, 6, 2, 2, 'F');
    doc.setFillColor(...red);
    doc.roundedRect(14, y + 8, Math.max(1, 182 * pProb / 100), 6, 2, 2, 'F');
    y += 26;

    // Recommendation
    sectionHead('Recommendation');
    doc.setFont('helvetica', 'normal');
    doc.setFontSize(10);
    doc.setTextColor(60, 60, 55);
    const recLines = doc.splitTextToSize(d.recommendation || 'Consult a qualified healthcare provider for further evaluation.', 178);
    doc.text(recLines, 14, y + 2);
    y += recLines.length * 6 + 10;

    // Model Info
    sectionHead('Model Information');
    doc.setFontSize(9);
    const info = [
      ['Model', d.model || 'EfficientNet-B0'],
      ['Device', d.device || 'N/A'],
      ['Inference Time', d.inference_time || 'N/A'],
      ['Filename', d.filename || 'N/A'],
    ];
    info.forEach(([label, val]) => {
      doc.setFont('helvetica', 'bold');
      doc.setTextColor(60, 60, 55);
      doc.text(`${label}:`, 14, y + 2);
      doc.setFont('helvetica', 'normal');
      doc.text(val, 55, y + 2);
      y += 7;
    });
    y += 8;

    // Disclaimer
    doc.setFillColor(255, 248, 220);
    doc.roundedRect(14, y, 182, 22, 3, 3, 'F');
    doc.setDrawColor(...gold);
    doc.roundedRect(14, y, 182, 22, 3, 3, 'S');
    doc.setFontSize(8);
    doc.setTextColor(120, 100, 20);
    doc.setFont('helvetica', 'bold');
    doc.text('DISCLAIMER', 20, y + 8);
    doc.setFont('helvetica', 'normal');
    doc.text('This report is for clinical decision support only. It is NOT a replacement for', 20, y + 14);
    doc.text('professional medical diagnosis. Always consult a qualified healthcare provider.', 20, y + 19);

    // Footer
    doc.setFontSize(7);
    doc.setTextColor(...gray);
    doc.text('MediVision AI v2.0 — Powered by EfficientNet & PyTorch', 105, 290, { align: 'center' });

    doc.save(`MediVision_Report_${Date.now()}.pdf`);
    showNotification('PDF report downloaded', 'success');
  };

  // ═══════════════════════════════════════════════════════════
  // NOTIFICATIONS
  // ═══════════════════════════════════════════════════════════
  function showNotification(msg, type = 'info') {
    const existing = document.querySelector('.mvi-toast');
    if (existing) existing.remove();

    const colors = { success: '#10b981', error: '#ef4444', info: '#eab308' };
    const icons = { success: 'fa-circle-check', error: 'fa-circle-exclamation', info: 'fa-info-circle' };

    const el = document.createElement('div');
    el.className = 'mvi-toast';
    el.innerHTML = `<i class="fas ${icons[type] || icons.info}"></i> ${msg}`;
    Object.assign(el.style, {
      position: 'fixed', bottom: '24px', right: '24px', zIndex: '9999',
      padding: '12px 22px', borderRadius: '10px', fontSize: '.88rem', fontWeight: '500',
      background: '#1a1a16', color: '#f5f5f0', border: `1px solid ${colors[type] || colors.info}`,
      boxShadow: `0 4px 24px rgba(0,0,0,.5)`,
      display: 'flex', alignItems: 'center', gap: '10px',
      animation: 'fadeUp .35s ease',
    });
    el.querySelector('i').style.color = colors[type] || colors.info;
    document.body.appendChild(el);
    setTimeout(() => { el.style.opacity = '0'; el.style.transition = 'opacity .3s'; setTimeout(() => el.remove(), 300); }, 3500);
  }

  // ═══════════════════════════════════════════════════════════
  // KEYBOARD SHORTCUTS
  // ═══════════════════════════════════════════════════════════
  document.addEventListener('keydown', e => {
    if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA') return;
    switch (e.key) {
      case '1': navigateTo('home'); break;
      case '2': navigateTo('diagnose'); break;
      case '3': navigateTo('history'); break;
      case '4': navigateTo('metrics'); break;
      case '5': navigateTo('about'); break;
    }
  });

  // ═══════════════════════════════════════════════════════════
  // CHATBOT
  // ═══════════════════════════════════════════════════════════
  const chatFab = $('#chatFab');
  const chatPanel = $('#chatPanel');
  const chatMessages = $('#chatMessages');
  const chatInput = $('#chatInput');
  const chatSendBtn = $('#chatSendBtn');
  const chatTyping = $('#chatTyping');

  chatFab.addEventListener('click', () => {
    chatFab.classList.toggle('open');
    chatPanel.classList.toggle('open');
    if (chatPanel.classList.contains('open')) {
      chatFab.innerHTML = '<i class="fas fa-xmark"></i>';
      chatInput.focus();
    } else {
      chatFab.innerHTML = '<i class="fas fa-robot"></i>';
    }
  });

  function addChatMsg(text, sender, time) {
    const div = document.createElement('div');
    div.className = `chat-msg ${sender}`;
    div.innerHTML = `${text}<span class="msg-time">${time || new Date().toLocaleTimeString([], {hour:'2-digit',minute:'2-digit'})}</span>`;
    chatMessages.appendChild(div);
    chatMessages.scrollTop = chatMessages.scrollHeight;
  }

  async function sendChatMessage() {
    const msg = chatInput.value.trim();
    if (!msg) return;
    addChatMsg(msg, 'user');
    chatInput.value = '';
    chatTyping.classList.add('show');
    chatMessages.scrollTop = chatMessages.scrollHeight;

    try {
      const res = await fetch('/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ message: msg }),
      });
      const data = await res.json();
      chatTyping.classList.remove('show');
      addChatMsg(data.reply || 'Sorry, I could not understand that.', 'bot', data.timestamp);
    } catch {
      chatTyping.classList.remove('show');
      addChatMsg('Connection error. Please try again.', 'bot');
    }
  }

  chatSendBtn.addEventListener('click', sendChatMessage);
  chatInput.addEventListener('keydown', e => {
    if (e.key === 'Enter') sendChatMessage();
  });

  // ═══════════════════════════════════════════════════════════
  // INIT
  // ═══════════════════════════════════════════════════════════
  initParticles();

})();
