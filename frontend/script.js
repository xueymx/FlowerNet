/* 花卉图像识别 · 前端交互
 * 两种识别方式：
 *   1) 图片识别：本地上传 → POST /predict
 *   2) 实时识别：摄像头连续取帧 → 节流 POST /predict → 画面内叠加结果
 * 约定：本文件不包含任何类别名称常量，所有类别文本均来自后端接口返回值。
 */
(function () {
  'use strict';

  var API_BASE = (function () {
    if (typeof window.FLOWER_API_BASE === 'string') return window.FLOWER_API_BASE;
    if (window.location.protocol === 'file:') return 'http://127.0.0.1:8000';
    return '';
  })();

  var MAX_BYTES = 10 * 1024 * 1024;
  var ALLOWED_MIME = ['image/jpeg', 'image/png', 'image/webp'];
  var ALLOWED_EXT = ['jpg', 'jpeg', 'png', 'webp'];
  var LOW_CONFIDENCE = 0.6;

  var LIVE = {
    HISTORY: 5,        // 参与投票的历史帧数
    FRAME_WIDTH: 384,  // 上传帧宽度，越小越快
    MIN_GAP: 240,      // 两帧最短间隔
    MAX_GAP: 900
  };

  var el = {
    statusChip: document.getElementById('statusChip'),
    statusText: document.getElementById('statusText'),
    notice: document.getElementById('notice'),
    retryConnBtn: document.getElementById('retryConnBtn'),
    modeDesc: document.getElementById('modeDesc'),
    panelTitle: document.getElementById('panelTitle'),
    panelSub: document.getElementById('panelSub'),

    paneImage: document.getElementById('paneImage'),
    paneLive: document.getElementById('paneLive'),

    dropzone: document.getElementById('dropzone'),
    fileInput: document.getElementById('fileInput'),
    previewWrap: document.getElementById('previewWrap'),
    previewImg: document.getElementById('previewImg'),
    fileName: document.getElementById('fileName'),
    fileSize: document.getElementById('fileSize'),
    fileType: document.getElementById('fileType'),
    clearBtn: document.getElementById('clearBtn'),
    predictBtn: document.getElementById('predictBtn'),

    cameraVideo: document.getElementById('cameraVideo'),
    cameraTip: document.getElementById('cameraTip'),
    liveToggle: document.getElementById('liveToggle'),
    liveCapture: document.getElementById('liveCapture'),
    liveMeta: document.getElementById('liveMeta'),
    liveOverlay: document.getElementById('liveOverlay'),
    liveName: document.getElementById('liveName'),
    liveBar: document.getElementById('liveBar'),
    liveDetail: document.getElementById('liveDetail'),
    liveFps: document.getElementById('liveFps'),

    modelTag: document.getElementById('modelTag'),
    result: document.getElementById('result')
  };

  var state = {
    mode: 'image',
    file: null,
    objectUrl: null,
    busy: false,
    online: false,
    mock: false,
    modelInfo: null,
    stream: null
  };

  var live = {
    running: false,
    busy: false,
    timer: null,
    fails: 0,
    latency: 0,
    fps: 0,
    history: [],
    stamps: []
  };

  var frameCanvas = null;
  var EMPTY_HTML = el.result.innerHTML;

  /* ---------------- 工具 ---------------- */

  function api(path) {
    return API_BASE + path;
  }

  function humanSize(bytes) {
    if (bytes < 1024) return bytes + ' B';
    if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(0) + ' KB';
    return (bytes / 1024 / 1024).toFixed(2) + ' MB';
  }

  function extOf(name) {
    var i = String(name || '').lastIndexOf('.');
    return i < 0 ? '' : String(name).slice(i + 1).toLowerCase();
  }

  function esc(text) {
    return String(text == null ? '' : text)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  function pct(value, digits) {
    var n = Number(value);
    if (!isFinite(n)) return '—';
    return (n * 100).toFixed(digits == null ? 1 : digits) + '%';
  }

  function setText(id, text) {
    var node = document.getElementById(id);
    if (node) node.textContent = text;
  }

  /* ---------------- 服务状态 ---------------- */

  function setStatus(kind, text) {
    el.statusChip.setAttribute('data-state', kind);
    el.statusText.textContent = text;
  }

  function setModelTag(text, muted) {
    el.modelTag.textContent = text;
    if (muted) el.modelTag.setAttribute('data-tone', 'muted');
    else el.modelTag.removeAttribute('data-tone');
  }

  function checkModel() {
    setStatus('checking', '正在连接服务');
    setModelTag('模型信息未获取', true);
    fetch(api('/model-info'), { cache: 'no-store' })
      .then(function (res) {
        if (!res.ok) throw new Error('HTTP ' + res.status);
        return res.json();
      })
      .then(function (info) {
        state.online = true;
        state.mock = Boolean(info && info.mock);
        state.modelInfo = info || {};
        el.notice.hidden = true;
        if (state.mock) {
          setStatus('demo', '演示模式 · 未接入真实模型');
          setModelTag('演示数据', true);
        } else {
          setStatus('online', '服务正常');
          var version = info.model_version || info.version || '在线';
          setModelTag(String(version), false);
        }
      })
      .catch(function () {
        state.online = false;
        setStatus('offline', '后端未连接');
        setModelTag('模型信息未获取', true);
        el.notice.hidden = false;
      });
  }

  /* ---------------- 识别方式切换 ---------------- */

  function setMode(mode) {
    if (mode === state.mode) return;
    state.mode = mode;
    var isLive = mode === 'live';

    Array.prototype.forEach.call(document.querySelectorAll('.seg-btn'), function (btn) {
      var active = btn.getAttribute('data-mode') === mode;
      btn.classList.toggle('is-active', active);
      btn.setAttribute('aria-selected', active ? 'true' : 'false');
    });

    el.paneImage.hidden = isLive;
    el.paneLive.hidden = !isLive;
    el.panelTitle.textContent = isLive ? '摄像头实时识别' : '选择图片';
    el.panelSub.textContent = isLive ? '连续取帧 · 约 0.4 秒刷新' : '单张 · 整图分类';
    el.modeDesc.textContent = isLive
      ? '打开摄像头连续取帧，画面内实时显示类别与置信度。'
      : '上传一张照片，返回类别、置信度与 Top-3 候选。';

    renderEmpty(true);

    if (isLive) startCamera();
    else stopCamera();
  }

  /* ---------------- 图片识别 ---------------- */

  function validate(file) {
    if (!file) return '请先选择一张图片';
    if (!file.size) return '文件为空，请重新选择';
    var mimeOk = file.type ? ALLOWED_MIME.indexOf(file.type) >= 0 : false;
    var extOk = ALLOWED_EXT.indexOf(extOf(file.name)) >= 0;
    if (!mimeOk && !extOk) return '仅支持 JPG、PNG、WEBP 格式的图片';
    if (file.size > MAX_BYTES) return '图片超过 10 MB，请压缩后重试';
    return null;
  }

  function releasePreview() {
    if (state.objectUrl) {
      URL.revokeObjectURL(state.objectUrl);
      state.objectUrl = null;
    }
  }

  function selectFile(file) {
    var err = validate(file);
    if (err) {
      showError(err);
      return;
    }
    releasePreview();
    state.file = file;
    state.objectUrl = URL.createObjectURL(file);

    el.previewImg.src = state.objectUrl;
    el.fileName.textContent = file.name || '未命名图片';
    el.fileSize.textContent = humanSize(file.size);
    el.fileType.textContent = (file.type || extOf(file.name)).replace('image/', '').toUpperCase();
    el.previewWrap.hidden = false;
    el.dropzone.hidden = true;
    el.predictBtn.disabled = false;
    renderEmpty(true);
  }

  function resetSelection() {
    releasePreview();
    state.file = null;
    el.fileInput.value = '';
    el.previewImg.removeAttribute('src');
    el.previewWrap.hidden = true;
    el.dropzone.hidden = false;
    el.predictBtn.disabled = true;
    renderEmpty(true);
  }

  /* ---------------- 结果渲染（单张） ---------------- */

  function renderEmpty() {
    el.result.innerHTML = EMPTY_HTML;
  }

  function renderLoading() {
    el.result.innerHTML =
      '<div class="result-loading">' +
      '<div class="spinner"></div>' +
      '<p>正在调用模型推理，请稍候…</p>' +
      '</div>';
  }

  function showError(message) {
    el.result.innerHTML =
      '<div class="result-error">' +
      '<div class="error-mark">!</div>' +
      '<p class="error-title">识别未完成</p>' +
      '<p class="error-detail">' + esc(message) + '</p>' +
      '<div class="error-actions"><button type="button" class="btn btn-ghost btn-sm" id="errorRetry">重新识别</button></div>' +
      '</div>';
    var retry = document.getElementById('errorRetry');
    if (retry) {
      retry.addEventListener('click', function () {
        if (state.file) predict();
        else renderEmpty();
      });
    }
  }

  function renderResult(data) {
    var top3 = Array.isArray(data.top3) ? data.top3.slice(0, 3) : [];
    var maxScore = top3.reduce(function (m, it) {
      var v = Number(it && it.score);
      return isFinite(v) && v > m ? v : m;
    }, 0);

    var rows = top3.map(function (item, index) {
      var score = Number(item && item.score);
      var width = maxScore > 0 ? Math.max(2, (score / maxScore) * 100) : 0;
      var name = item.label_zh ? item.label_zh + ' · ' + item.class : item.class;
      return (
        '<div class="top3-row' + (index === 0 ? ' is-first' : '') + '">' +
        '<span class="top3-name" title="' + esc(name) + '">' + esc(name) + '</span>' +
        '<span class="top3-track"><span style="width:' + width.toFixed(1) + '%"></span></span>' +
        '<span class="top3-score">' + pct(score) + '</span>' +
        '</div>'
      );
    }).join('');

    var conf = Number(data.confidence);
    var confWidth = isFinite(conf) ? Math.max(2, Math.min(100, conf * 100)) : 0;
    var lowConfidence = isFinite(conf) && conf < LOW_CONFIDENCE;

    var warn = lowConfidence
      ? '<p class="warn-note">置信度低于 ' + (LOW_CONFIDENCE * 100) + '%，结果仅供参考，建议人工确认。</p>'
      : '';

    var latency = data.latency_ms != null ? Number(data.latency_ms).toFixed(1) + ' ms' : '—';
    var version = data.model_version || (state.modelInfo && state.modelInfo.model_version) || '—';
    var modelName = data.model_name || (state.modelInfo && state.modelInfo.model_name) || '未提供';

    el.result.innerHTML =
      '<div class="predicted">' +
      '<p class="predicted-label">预测类别</p>' +
      '<div class="predicted-main">' +
      '<span class="predicted-name">' + esc(data.label_zh || data.prediction || '—') + '</span>' +
      '<span class="predicted-en">' + esc(data.prediction || '') + '</span>' +
      '</div>' +
      '<div class="confidence">' +
      '<div class="confidence-line"><span>置信度</span><span class="confidence-value">' + pct(conf) + '</span></div>' +
      '<div class="bar"><span style="width:' + confWidth.toFixed(1) + '%"></span></div>' +
      '</div>' +
      warn +
      '</div>' +
      '<div class="top3">' +
      '<p class="top3-title">Top-3 候选</p>' +
      (rows || '<p class="top3-title" style="font-weight:400">接口未返回候选列表</p>') +
      '</div>' +
      '<div class="result-foot">' +
      '<span>推理耗时 <strong>' + latency + '</strong></span>' +
      '<span>模型 <strong>' + esc(modelName) + '</strong></span>' +
      '<span>版本 <strong>' + esc(version) + '</strong></span>' +
      '</div>';
  }

  function setBusy(busy) {
    state.busy = busy;
    el.predictBtn.classList.toggle('is-busy', busy);
    el.predictBtn.disabled = busy || !state.file;
    el.predictBtn.textContent = busy ? '识别中' : '开始识别';
  }

  function predict() {
    if (state.busy) return;
    var err = validate(state.file);
    if (err) {
      showError(err);
      return;
    }

    setBusy(true);
    renderLoading();

    var form = new FormData();
    form.append('file', state.file, state.file.name || 'upload.jpg');

    fetch(api('/predict'), { method: 'POST', body: form })
      .then(function (res) {
        return res.json().catch(function () { return {}; }).then(function (body) {
          if (!res.ok) throw new Error(body.detail || body.message || ('服务返回状态码 ' + res.status));
          return body;
        });
      })
      .then(function (data) {
        if (data && data.mock) setStatus('demo', '演示模式 · 未接入真实模型');
        renderResult(data || {});
      })
      .catch(function (e) {
        var msg = e && e.message ? e.message : '';
        if (/Failed to fetch|NetworkError|Load failed/i.test(msg) || !msg) {
          msg = '无法连接推理服务，请确认后端已启动（默认 http://127.0.0.1:8000）。';
          state.online = false;
          setStatus('offline', '后端未连接');
          el.notice.hidden = false;
        }
        showError(msg);
      })
      .then(function () {
        setBusy(false);
      });
  }

  /* ---------------- 实时识别 ---------------- */

  function setLiveButton(text, disabled) {
    el.liveToggle.textContent = text;
    el.liveToggle.disabled = Boolean(disabled);
  }

  function startCamera() {
    if (state.stream) {
      beginLive();
      return;
    }
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      el.cameraTip.hidden = false;
      el.cameraTip.textContent = '当前浏览器或访问方式不支持调用摄像头，请改用图片识别。';
      setLiveButton('开启摄像头', true);
      return;
    }

    el.cameraTip.hidden = false;
    el.cameraTip.textContent = '正在请求摄像头权限…';
    setLiveButton('正在启动…', true);

    navigator.mediaDevices
      .getUserMedia({ video: { facingMode: 'environment', width: { ideal: 1280 } }, audio: false })
      .then(function (stream) {
        state.stream = stream;
        el.cameraVideo.srcObject = stream;
        el.liveCapture.disabled = false;
        if (el.cameraVideo.readyState >= 2) beginLive();
        else el.cameraVideo.addEventListener('loadeddata', beginLive, { once: true });
      })
      .catch(function (e) {
        var name = e && e.name ? e.name : '';
        var tip = '无法打开摄像头';
        if (name === 'NotAllowedError') tip = '摄像头权限被拒绝，请在浏览器地址栏允许后重试';
        else if (name === 'NotFoundError') tip = '未检测到可用摄像头';
        else if (window.location.protocol !== 'https:' && window.location.hostname !== 'localhost' && window.location.hostname !== '127.0.0.1') {
          tip = '摄像头需要在 https 或 localhost 下才能使用';
        }
        el.cameraTip.hidden = false;
        el.cameraTip.textContent = tip;
        setLiveButton('开启摄像头', false);
      });
  }

  function beginLive() {
    el.cameraTip.hidden = true;
    el.liveCapture.disabled = false;
    el.liveMeta.textContent = '识别中';
    setLiveButton('关闭摄像头', false);
    startLive();
  }

  function stopCamera() {
    stopLive();
    if (state.stream) {
      state.stream.getTracks().forEach(function (track) { track.stop(); });
      state.stream = null;
    }
    el.cameraVideo.srcObject = null;
    el.cameraTip.hidden = false;
    el.cameraTip.textContent = state.mode === 'live' ? '摄像头已关闭' : '摄像头未启动';
    el.liveCapture.disabled = true;
    el.liveMeta.textContent = '—';
    el.liveFps.textContent = '— 帧/秒';
    setLiveButton('开启摄像头', false);
  }

  function startLive() {
    if (live.running || !state.stream) return;
    live.running = true;
    live.fails = 0;
    live.latency = 0;
    live.fps = 0;
    live.history = [];
    live.stamps = [];
    el.liveOverlay.hidden = false;
    el.liveName.textContent = '—';
    el.liveBar.style.width = '0%';
    el.liveDetail.textContent = '正在接入模型…';
    el.liveFps.textContent = '— 帧/秒';
    ensureLivePanel();
    scheduleLive(120);
  }

  function stopLive() {
    live.running = false;
    live.busy = false;
    if (live.timer) {
      clearTimeout(live.timer);
      live.timer = null;
    }
    el.liveOverlay.hidden = true;
  }

  function scheduleLive(delay) {
    if (!live.running) return;
    live.timer = setTimeout(runLiveFrame, delay);
  }

  function grabFrame() {
    var video = el.cameraVideo;
    var vw = video.videoWidth || 640;
    var vh = video.videoHeight || 480;
    var width = Math.min(LIVE.FRAME_WIDTH, vw);
    var height = Math.max(1, Math.round(width * vh / vw));

    if (!frameCanvas) frameCanvas = document.createElement('canvas');
    if (frameCanvas.width !== width || frameCanvas.height !== height) {
      frameCanvas.width = width;
      frameCanvas.height = height;
    }
    frameCanvas.getContext('2d').drawImage(video, 0, 0, width, height);
    return frameCanvas;
  }

  function runLiveFrame() {
    live.timer = null;
    if (!live.running) return;
    if (live.busy) return scheduleLive(120);
    if (document.hidden) return scheduleLive(600);

    var video = el.cameraVideo;
    if (!video.videoWidth) return scheduleLive(200);

    grabFrame().toBlob(function (blob) {
      if (!blob || !live.running) return scheduleLive(240);

      live.busy = true;
      var started = performance.now();
      var form = new FormData();
      form.append('file', blob, 'frame.jpg');

      fetch(api('/predict'), { method: 'POST', body: form })
        .then(function (res) {
          return res.json().catch(function () { return {}; }).then(function (body) {
            if (!res.ok) throw new Error(body.detail || body.message || ('服务返回 ' + res.status));
            return body;
          });
        })
        .then(function (data) {
          if (!live.running) return;
          live.fails = 0;
          live.latency = Number(data.latency_ms) || (performance.now() - started);
          pushHistory(data);
          renderLive(data);
        })
        .catch(function (e) {
          if (!live.running) return;
          live.fails += 1;
          var msg = e && e.message ? e.message : '请求失败';
          el.liveDetail.textContent = live.fails >= 3
            ? '服务中断，正在重试…'
            : '网络抖动：' + msg.slice(0, 22);
        })
        .then(function () {
          live.busy = false;
          if (!live.running) return;
          var gap = live.fails >= 3 ? 1000 : Math.max(LIVE.MIN_GAP, Math.min(LIVE.MAX_GAP, live.latency * 1.4));
          scheduleLive(gap);
        });
    }, 'image/jpeg', 0.82);
  }

  function pushHistory(data) {
    live.history.push({
      key: data.prediction,
      label: data.label_zh || data.prediction,
      score: Number(data.confidence) || 0
    });
    while (live.history.length > LIVE.HISTORY) live.history.shift();
  }

  /* 多帧加权投票：越新的帧权重越高，抑制单帧误判造成的跳变 */
  function aggregate() {
    if (!live.history.length) return null;
    var buckets = {};
    var totalWeight = 0;

    live.history.forEach(function (item, index) {
      var weight = index + 1;
      totalWeight += weight;
      var bucket = buckets[item.key];
      if (!bucket) bucket = buckets[item.key] = { key: item.key, label: item.label, weight: 0, scoreSum: 0 };
      bucket.weight += weight;
      bucket.scoreSum += item.score * weight;
    });

    var best = null;
    Object.keys(buckets).forEach(function (key) {
      if (!best || buckets[key].weight > best.weight) best = buckets[key];
    });
    if (!best) return null;
    return {
      key: best.key,
      label: best.label,
      share: best.weight / totalWeight,
      score: best.scoreSum / best.weight
    };
  }

  function noteFrame() {
    var now = performance.now();
    live.stamps.push(now);
    while (live.stamps.length && now - live.stamps[0] > 1500) live.stamps.shift();
    var span = live.stamps.length > 1
      ? (live.stamps[live.stamps.length - 1] - live.stamps[0]) / 1000
      : 0;
    live.fps = span > 0 ? live.stamps.length / span : 0;
  }

  function renderLive(data) {
    var agg = aggregate();
    if (!agg) return;
    noteFrame();

    el.liveName.textContent = agg.label;
    el.liveBar.style.width = Math.max(4, Math.min(100, agg.score * 100)).toFixed(1) + '%';
    el.liveDetail.textContent = '最近 ' + live.history.length + ' 帧加权 · 延迟 ' + Math.round(live.latency) + ' ms';
    el.liveFps.textContent = (live.fps ? live.fps.toFixed(1) : '—') + ' 帧/秒';

    updateLivePanel(agg, data);
  }

  /* ---------------- 实时结果面板 ---------------- */

  function ensureLivePanel() {
    if (document.getElementById('livePanel')) return;

    var rows = '';
    for (var i = 1; i <= 3; i++) {
      rows +=
        '<div class="top3-row" id="rpRow' + i + '">' +
        '<span class="top3-name" id="rpName' + i + '">—</span>' +
        '<span class="top3-track"><span id="rpTrk' + i + '"></span></span>' +
        '<span class="top3-score" id="rpScore' + i + '">—</span>' +
        '</div>';
    }

    el.result.innerHTML =
      '<div class="live-panel" id="livePanel">' +
      '<div class="predicted">' +
      '<p class="predicted-label">实时识别结果</p>' +
      '<div class="predicted-main">' +
      '<span class="predicted-name" id="rpLabel">—</span>' +
      '<span class="predicted-en" id="rpEn"></span>' +
      '</div>' +
      '<div class="confidence">' +
      '<div class="confidence-line"><span>置信度</span><span class="confidence-value" id="rpConf">—</span></div>' +
      '<div class="bar"><span id="rpBar" style="width:0%"></span></div>' +
      '</div>' +
      '<p class="warn-note" id="rpWarn" hidden>置信度偏低，结果仅供参考，建议人工确认。</p>' +
      '</div>' +
      '<div class="top3">' +
      '<p class="top3-title">最新一帧 Top-3</p>' +
      rows +
      '</div>' +
      '<div class="result-foot">' +
      '<span>刷新 <strong id="rpFps">—</strong></span>' +
      '<span>延迟 <strong id="rpLat">—</strong></span>' +
      '<span>版本 <strong id="rpVer">—</strong></span>' +
      '</div>' +
      '</div>';
  }

  function updateLivePanel(agg, data) {
    setText('rpLabel', agg.label);
    setText('rpEn', agg.key || '');

    var conf = agg.score;
    setText('rpConf', pct(conf));
    var bar = document.getElementById('rpBar');
    if (bar) bar.style.width = Math.max(2, Math.min(100, conf * 100)).toFixed(1) + '%';
    var warn = document.getElementById('rpWarn');
    if (warn) warn.hidden = isFinite(conf) && conf >= LOW_CONFIDENCE;

    var top3 = Array.isArray(data.top3) ? data.top3.slice(0, 3) : [];
    var maxScore = top3.reduce(function (m, it) {
      var v = Number(it && it.score);
      return isFinite(v) && v > m ? v : m;
    }, 0);

    for (var i = 1; i <= 3; i++) {
      var row = document.getElementById('rpRow' + i);
      var item = top3[i - 1];
      if (!row) continue;
      row.hidden = !item;
      if (!item) continue;
      var score = Number(item.score) || 0;
      setText('rpName' + i, item.label_zh ? item.label_zh + ' · ' + item.class : item.class);
      setText('rpScore' + i, pct(score));
      var track = document.getElementById('rpTrk' + i);
      if (track) track.style.width = (maxScore > 0 ? Math.max(2, (score / maxScore) * 100) : 0).toFixed(1) + '%';
      row.classList.toggle('is-first', i === 1);
    }

    setText('rpFps', (live.fps ? live.fps.toFixed(1) : '—') + ' 帧/秒');
    setText('rpLat', Math.round(live.latency) + ' ms');
    var version = data.model_version || (state.modelInfo && state.modelInfo.model_version) || '—';
    setText('rpVer', version);
  }

  /* 把当前帧冻结成一张图，切到图片识别继续走完整流程 */
  function captureFrame() {
    var video = el.cameraVideo;
    if (!video.videoWidth) return;
    var canvas = document.createElement('canvas');
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    canvas.getContext('2d').drawImage(video, 0, 0, canvas.width, canvas.height);
    canvas.toBlob(function (blob) {
      if (!blob) return;
      var stamp = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19);
      var file = new File([blob], 'camera-' + stamp + '.jpg', { type: 'image/jpeg' });
      setMode('image');
      selectFile(file);
    }, 'image/jpeg', 0.92);
  }

  /* ---------------- 事件绑定 ---------------- */

  Array.prototype.forEach.call(document.querySelectorAll('.seg-btn'), function (btn) {
    btn.addEventListener('click', function () {
      setMode(btn.getAttribute('data-mode'));
    });
  });

  el.dropzone.addEventListener('click', function () { el.fileInput.click(); });
  el.dropzone.addEventListener('keydown', function (e) {
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      el.fileInput.click();
    }
  });

  el.fileInput.addEventListener('change', function () {
    var file = el.fileInput.files && el.fileInput.files[0];
    if (file) selectFile(file);
  });

  ['dragenter', 'dragover'].forEach(function (type) {
    el.dropzone.addEventListener(type, function (e) {
      e.preventDefault();
      el.dropzone.classList.add('is-dragover');
    });
  });

  ['dragleave', 'drop'].forEach(function (type) {
    el.dropzone.addEventListener(type, function (e) {
      e.preventDefault();
      if (type === 'dragleave' && el.dropzone.contains(e.relatedTarget)) return;
      el.dropzone.classList.remove('is-dragover');
    });
  });

  el.dropzone.addEventListener('drop', function (e) {
    var file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
    if (file) selectFile(file);
  });

  el.clearBtn.addEventListener('click', resetSelection);
  el.predictBtn.addEventListener('click', predict);

  el.liveToggle.addEventListener('click', function () {
    if (state.stream) stopCamera();
    else startCamera();
  });
  el.liveCapture.addEventListener('click', captureFrame);

  // 切到后台时停掉取帧，回来再继续
  document.addEventListener('visibilitychange', function () {
    if (document.hidden) {
      if (live.timer) {
        clearTimeout(live.timer);
        live.timer = null;
      }
    } else if (live.running && !live.timer) {
      scheduleLive(200);
    }
  });

  // 离开实时模式时释放摄像头，避免指示灯常亮
  window.addEventListener('beforeunload', stopCamera);

  el.retryConnBtn.addEventListener('click', checkModel);

  checkModel();
})();
