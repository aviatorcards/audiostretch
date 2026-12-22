/**
 * AudioStretch Application Controller
 * Connects the Background Web Worker Phase Vocoder DSP engine to the dual-waveform UI,
 * practice looper, 440Hz fine-tune calibrator, and WAV exporter.
 */

(() => {
  const { WORKER_CODE, WORKLET_PROCESSOR_CODE, StereoRingBuffer, TimeStretchEngine } =
    window.AudioStretchDSP;

  const TARGET_PREBUFFER_SAMPLES = 24576; // ~0.55s lookahead buffer

  // --- Application State ---
  const state = {
    audioCtx: null,
    workletNode: null,
    scriptNode: null,
    usingWorklet: false,

    // Background Worker & Ring Buffer
    dspWorker: null,
    workerReadyResolver: null,
    pendingChunksRequest: false,
    ringBuffer: new StereoRingBuffer(65536),
    localFallbackEngine: null,

    // Audio data (decoded upfront in memory)
    trackName: '',
    sampleRate: 44100,
    numChannels: 2,
    durationSamples: 0,
    durationSec: 0,
    channelData: null, // Array of Float32Array
    monoPeaks: null,   // Precomputed min/max pyramid

    // Playback & DSP parameters
    playing: false,
    playbackSamples: 0,
    lastPosUpdateMs: 0,
    speed: 1.0,
    pitchSemitones: 0,
    pitchCents: 0,
    fftSize: 4096,

    // Looping
    loopEnabled: false,
    loopStartSec: 0,
    loopEndSec: 0,
    savedLoops: [],

    // Speed Trainer (Auto-Ramp)
    trainerEnabled: false,
    trainerRepCount: 0,

    // Detail waveform zoom (visible span in seconds)
    zoomSpanSec: 12.0,

    // Offscreen Overview Waveform Cache (avoids redrawing 100k blocks at 60fps)
    overviewStaticCanvas: document.createElement('canvas'),
    overviewStaticDirty: true,
    overviewSize: { w: 0, h: 0, dpr: 1 },
    detailSize: { w: 0, h: 0, dpr: 1 },

    // Throttling timers for slider / scrub responsiveness
    paramSyncTimer: null,
    seekSyncTimer: null,

    // Reference Tone Generator
    refToneActive: false,
    refOsc: null,
    refGain: null
  };

  // --- DOM Elements ---
  const el = {
    dropOverlay: document.getElementById('drop-overlay'),
    loadingOverlay: document.getElementById('loading-overlay'),
    loadingTitle: document.getElementById('loading-title'),
    loadingSub: document.getElementById('loading-sub'),
    loadingBar: document.getElementById('loading-bar'),

    trackName: document.getElementById('track-name'),
    fileInput: document.getElementById('file-input'),
    btnOpenFile: document.getElementById('btn-open-file'),
    btnDemoTrack: document.getElementById('btn-demo-track'),
    fftSizeSelect: document.getElementById('fft-size-select'),
    btnExportWav: document.getElementById('btn-export-wav'),

    timeCurrent: document.getElementById('time-current'),
    timeTotal: document.getElementById('time-total'),
    loopReadout: document.getElementById('loop-readout'),
    btnZoomOut: document.getElementById('btn-zoom-out'),
    btnZoomIn: document.getElementById('btn-zoom-in'),
    zoomLabel: document.getElementById('zoom-label'),

    canvasOverview: document.getElementById('canvas-overview'),
    canvasDetail: document.getElementById('canvas-detail'),

    btnPlay: document.getElementById('btn-play'),
    btnRestart: document.getElementById('btn-restart'),
    btnSeekBack: document.getElementById('btn-seek-back'),
    btnSeekFwd: document.getElementById('btn-seek-fwd'),

    btnSetIn: document.getElementById('btn-set-in'),
    btnSetOut: document.getElementById('btn-set-out'),
    btnLoopToggle: document.getElementById('btn-loop-toggle'),
    btnLoopHalf: document.getElementById('btn-loop-half'),
    btnLoopDouble: document.getElementById('btn-loop-double'),
    btnLoopShiftLeft: document.getElementById('btn-loop-shift-left'),
    btnLoopShiftRight: document.getElementById('btn-loop-shift-right'),
    btnLoopClear: document.getElementById('btn-loop-clear'),

    btnSaveLoop: document.getElementById('btn-save-loop'),
    savedLoopsList: document.getElementById('saved-loops-list'),

    btnTrainerToggle: document.getElementById('btn-trainer-toggle'),
    trainerStep: document.getElementById('trainer-step'),
    trainerEvery: document.getElementById('trainer-every'),
    trainerMax: document.getElementById('trainer-max'),
    trainerStatus: document.getElementById('trainer-status'),

    speedBadge: document.getElementById('speed-badge'),
    speedMeta: document.getElementById('speed-meta'),
    speedSlider: document.getElementById('speed-slider'),

    pitchBadge: document.getElementById('pitch-badge'),
    pitchMeta: document.getElementById('pitch-meta'),
    pitchSlider: document.getElementById('pitch-slider'),

    centsBadge: document.getElementById('cents-badge'),
    centsSourceHz: document.getElementById('cents-source-hz'),
    centsTotalRatio: document.getElementById('cents-total-ratio'),
    centsSlider: document.getElementById('cents-slider'),

    refNoteSelect: document.getElementById('ref-note-select'),
    btnRefTone: document.getElementById('btn-ref-tone')
  };

  // --- Formatting Helpers ---
  function formatTime(sec) {
    if (!Number.isFinite(sec) || sec < 0) sec = 0;
    const mins = Math.floor(sec / 60);
    const rem = sec - mins * 60;
    const secs = Math.floor(rem);
    const hundredths = Math.floor((rem - secs) * 100);
    return (
      String(mins).padStart(2, '0') +
      ':' +
      String(secs).padStart(2, '0') +
      '.' +
      String(hundredths).padStart(2, '0')
    );
  }

  function clamp(val, min, max) {
    return Math.max(min, Math.min(max, val));
  }

  function setLoadingOverlay(visible, title, sub, progressPct) {
    if (!el.loadingOverlay) return;
    if (visible) {
      if (title) el.loadingTitle.textContent = title;
      if (sub) el.loadingSub.textContent = sub;
      if (typeof progressPct === 'number') {
        el.loadingBar.style.width = `${clamp(progressPct, 5, 100)}%`;
      }
      el.loadingOverlay.classList.add('active');
    } else {
      el.loadingOverlay.classList.remove('active');
    }
  }

  // --- Background DSP Worker & Web Audio Output Pipeline ---
  function initDSPWorker() {
    if (state.dspWorker || state.localFallbackEngine) return;

    try {
      const blob = new Blob([WORKER_CODE], { type: 'application/javascript' });
      const blobUrl = URL.createObjectURL(blob);
      const worker = new Worker(blobUrl);
      URL.revokeObjectURL(blobUrl);

      worker.onmessage = (e) => {
        const msg = e.data;
        if (msg.type === 'ready') {
          if (state.workerReadyResolver) {
            const resolve = state.workerReadyResolver;
            state.workerReadyResolver = null;
            resolve();
          }
          return;
        }

        if (msg.type === 'chunks') {
          state.pendingChunksRequest = false;
          const chunks = msg.chunks || [];

          for (let i = 0; i < chunks.length; i++) {
            if (chunks[i].wrappedLoop) {
              onLoopWrapped();
            }
          }

          if (state.usingWorklet && state.workletNode) {
            const transfer = [];
            for (let i = 0; i < chunks.length; i++) {
              transfer.push(chunks[i].left.buffer, chunks[i].right.buffer);
            }
            state.workletNode.port.postMessage(
              {
                type: 'chunks',
                flush: msg.flush,
                chunks
              },
              transfer
            );
          } else {
            if (msg.flush) {
              state.ringBuffer.flushWithCrossfade();
            }
            for (let i = 0; i < chunks.length; i++) {
              const c = chunks[i];
              state.ringBuffer.pushChunk(
                c.left,
                c.right,
                c.posStart,
                c.posEnd,
                c.speed,
                c.loopEnabled,
                c.loopStart,
                c.loopEnd,
                c.ended
              );
            }
          }
        }
      };

      state.dspWorker = worker;
    } catch (err) {
      console.warn('Web Worker fallback to in-thread pre-bufferer:', err);
      state.localFallbackEngine = new TimeStretchEngine(2, state.fftSize);
    }
  }

  function requestMoreChunksIfNeeded(currentAvailable) {
    if (!state.playing || !state.channelData) return;
    if (currentAvailable >= TARGET_PREBUFFER_SAMPLES) return;

    const neededChunks = Math.max(
      1,
      Math.min(4, Math.ceil((TARGET_PREBUFFER_SAMPLES - currentAvailable) / 4096))
    );

    if (state.dspWorker) {
      if (!state.pendingChunksRequest) {
        state.pendingChunksRequest = true;
        state.dspWorker.postMessage({ type: 'needChunks', count: neededChunks });
      }
    } else if (state.localFallbackEngine) {
      renderFallbackChunks(neededChunks, false, false);
    }
  }

  function renderFallbackChunks(count, flush, forceRender) {
    const eng = state.localFallbackEngine;
    if (!eng || !eng.sourceBuffers || eng.sourceLength === 0) return;
    const prevPlay = eng.playing;
    if (forceRender) eng.playing = true;
    if (flush) state.ringBuffer.flushWithCrossfade();

    for (let c = 0; c < count; c++) {
      if (!eng.playing) break;
      const posStart = eng.playbackPos;
      const outL = new Float32Array(4096);
      const outR = new Float32Array(4096);
      const status = eng.process([outL, outR], 4096);
      if (status.wrappedLoop) onLoopWrapped();
      state.ringBuffer.pushChunk(
        outL,
        outR,
        posStart,
        status.playbackPos,
        eng.speed,
        eng.loopEnabled,
        eng.loopStart,
        eng.loopEnd,
        status.ended
      );
      if (status.ended) break;
    }

    if (forceRender) eng.playing = prevPlay;
  }

  async function ensureAudioEngine() {
    initDSPWorker();

    if (state.audioCtx) {
      if (state.audioCtx.state === 'suspended') {
        await state.audioCtx.resume();
      }
      return;
    }

    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    const ctx = new AudioCtx();
    state.audioCtx = ctx;
    state.sampleRate = ctx.sampleRate;

    let workletLoaded = false;
    if (ctx.audioWorklet) {
      try {
        const blob = new Blob([WORKLET_PROCESSOR_CODE], { type: 'application/javascript' });
        const blobUrl = URL.createObjectURL(blob);
        await ctx.audioWorklet.addModule(blobUrl);
        URL.revokeObjectURL(blobUrl);

        const node = new AudioWorkletNode(ctx, 'timestretch-processor', {
          numberOfInputs: 0,
          numberOfOutputs: 1,
          outputChannelCount: [2]
        });

        node.port.onmessage = (e) => {
          const msg = e.data;
          if (msg.type === 'state') {
            if (msg.playbackPos >= 0) {
              state.playbackSamples = msg.playbackPos;
              state.lastPosUpdateMs = performance.now();
            }
            if (msg.ended) {
              state.playing = false;
              state.playbackSamples = 0;
              sendToWorker({ type: 'setPlay', playing: false });
              sendToWorker({ type: 'seek', samplePos: 0 });
              updatePlayButtonUI();
              return;
            }
            requestMoreChunksIfNeeded(msg.available);
          }
        };

        node.connect(ctx.destination);
        state.workletNode = node;
        state.usingWorklet = true;
        workletLoaded = true;
      } catch (err) {
        console.warn('AudioWorklet unavailable, using RingBuffer ScriptProcessorNode:', err);
      }
    }

    if (!workletLoaded) {
      // Lightweight Ring-Buffer consumer (4096 frames = ~93ms buffer, zero FFTs on main thread!)
      state.usingWorklet = false;
      const scriptNode = ctx.createScriptProcessor(4096, 0, 2);
      scriptNode.onaudioprocess = (event) => {
        const outL = event.outputBuffer.getChannelData(0);
        const outR = event.outputBuffer.getChannelData(1);

        if (!state.playing) {
          outL.fill(0);
          outR.fill(0);
          return;
        }

        const res = state.ringBuffer.pull(outL, outR, outL.length);
        if (res.playbackPos >= 0) {
          state.playbackSamples = res.playbackPos;
          state.lastPosUpdateMs = performance.now();
        }

        if (res.ended) {
          state.playing = false;
          state.playbackSamples = 0;
          sendToWorker({ type: 'setPlay', playing: false });
          sendToWorker({ type: 'seek', samplePos: 0 });
          updatePlayButtonUI();
          return;
        }

        requestMoreChunksIfNeeded(state.ringBuffer.available());
      };
      scriptNode.connect(ctx.destination);
      state.scriptNode = scriptNode;
    }
  }

  function sendToWorker(msg) {
    if (state.dspWorker) {
      state.dspWorker.postMessage(msg);
    } else if (state.localFallbackEngine) {
      const eng = state.localFallbackEngine;
      switch (msg.type) {
        case 'loadBuffer':
          eng.setAudioBuffers(msg.channels, msg.sampleRate);
          eng.speed = msg.speed;
          eng.pitchSemitones = msg.pitchSemitones;
          eng.pitchCents = msg.pitchCents;
          eng.setFFTSize(msg.fftSize);
          eng.loopEnabled = msg.loopEnabled;
          eng.loopStart = msg.loopStart;
          eng.loopEnd = msg.loopEnd;
          renderFallbackChunks(6, true, true);
          if (state.workerReadyResolver) {
            const r = state.workerReadyResolver;
            state.workerReadyResolver = null;
            r();
          }
          break;
        case 'setPlay':
          eng.playing = Boolean(msg.playing);
          if (eng.playing && msg.needInitial) {
            renderFallbackChunks(6, false, false);
          }
          break;
        case 'seek':
          eng.seek(msg.samplePos);
          renderFallbackChunks(5, true, true);
          break;
        case 'setParams':
          if (typeof msg.speed === 'number') eng.speed = msg.speed;
          if (typeof msg.pitchSemitones === 'number') eng.pitchSemitones = msg.pitchSemitones;
          if (typeof msg.pitchCents === 'number') eng.pitchCents = msg.pitchCents;
          if (typeof msg.currentSamplePos === 'number') {
            eng.srcReadPos = msg.currentSamplePos;
            eng.playbackPos = msg.currentSamplePos;
            renderFallbackChunks(4, true, true);
          }
          break;
        case 'setLoop':
          if (typeof msg.enabled === 'boolean') eng.loopEnabled = msg.enabled;
          if (typeof msg.start === 'number') eng.loopStart = msg.start;
          if (typeof msg.end === 'number') eng.loopEnd = msg.end;
          if (typeof msg.currentSamplePos === 'number') {
            eng.srcReadPos = msg.currentSamplePos;
            eng.playbackPos = msg.currentSamplePos;
            renderFallbackChunks(4, true, true);
          }
          break;
        case 'setFFTSize':
          if (typeof msg.currentSamplePos === 'number') {
            eng.playbackPos = msg.currentSamplePos;
          }
          eng.setFFTSize(msg.fftSize);
          renderFallbackChunks(5, true, true);
          break;
      }
    }
  }

  function scheduleParamSync() {
    if (state.paramSyncTimer) return;
    state.paramSyncTimer = setTimeout(() => {
      state.paramSyncTimer = null;
      state.pendingChunksRequest = false;
      sendToWorker({
        type: 'setParams',
        speed: state.speed,
        pitchSemitones: state.pitchSemitones,
        pitchCents: state.pitchCents,
        currentSamplePos: state.playbackSamples
      });
    }, 45);
  }

  function syncLoopToEngine() {
    state.pendingChunksRequest = false;
    sendToWorker({
      type: 'setLoop',
      enabled: state.loopEnabled,
      start: Math.round(state.loopStartSec * state.sampleRate),
      end: Math.round(state.loopEndSec * state.sampleRate),
      currentSamplePos: state.playbackSamples
    });
  }

  // --- Upfront Track Decoding, Peak Pyramid & Pre-Buffering ---
  async function loadDecodedAudioBuffer(audioBuffer, name, initialLoop = null) {
    const numChannels = audioBuffer.numberOfChannels;
    const length = audioBuffer.length;
    const sampleRate = audioBuffer.sampleRate;

    const channels = [];
    for (let ch = 0; ch < numChannels; ch++) {
      const copy = new Float32Array(length);
      copy.set(audioBuffer.getChannelData(ch));
      channels.push(copy);
    }
    if (numChannels === 1) {
      const copyR = new Float32Array(length);
      copyR.set(channels[0]);
      channels.push(copyR);
    }

    state.trackName = name;
    state.sampleRate = sampleRate;
    state.numChannels = channels.length;
    state.durationSamples = length;
    state.durationSec = length / sampleRate;
    state.channelData = channels;
    state.playbackSamples = 0;
    state.lastPosUpdateMs = performance.now();

    if (initialLoop) {
      state.loopEnabled = Boolean(initialLoop.enabled);
      state.loopStartSec = initialLoop.startSec || 0;
      state.loopEndSec = initialLoop.endSec || 0;
    } else {
      state.loopEnabled = false;
      state.loopStartSec = 0;
      state.loopEndSec = 0;
    }
    state.trainerRepCount = 0;

    setLoadingOverlay(true, 'Building Waveform Cache...', `Analyzing ${(length / sampleRate).toFixed(1)}s stereo audio`, 65);
    await new Promise((r) => setTimeout(r, 15));

    buildWaveformPeaks(channels, length);
    state.overviewStaticDirty = true;
    loadSavedLoopsForTrack();

    setLoadingOverlay(true, 'Pre-Buffering Phase Vocoder...', 'Rendering initial time-stretched lookahead buffer', 88);

    // Clear any old samples in consumer buffer
    state.ringBuffer.clear();
    if (state.usingWorklet && state.workletNode) {
      state.workletNode.port.postMessage({ type: 'clear' });
    }

    // Send cloned channels to Worker and wait for upfront pre-buffer completion
    const workerChannels = channels.map((ch) => new Float32Array(ch));
    const readyPromise = new Promise((resolve) => {
      state.workerReadyResolver = resolve;
      // Safety timeout in case worker doesn't respond
      setTimeout(resolve, 1500);
    });

    if (state.dspWorker) {
      state.dspWorker.postMessage(
        {
          type: 'loadBuffer',
          channels: workerChannels,
          sampleRate,
          speed: state.speed,
          pitchSemitones: state.pitchSemitones,
          pitchCents: state.pitchCents,
          fftSize: state.fftSize,
          loopEnabled: state.loopEnabled,
          loopStart: Math.round(state.loopStartSec * sampleRate),
          loopEnd: Math.round(state.loopEndSec * sampleRate)
        },
        workerChannels.map((c) => c.buffer)
      );
    } else {
      sendToWorker({
        type: 'loadBuffer',
        channels: workerChannels,
        sampleRate,
        speed: state.speed,
        pitchSemitones: state.pitchSemitones,
        pitchCents: state.pitchCents,
        fftSize: state.fftSize,
        loopEnabled: state.loopEnabled,
        loopStart: Math.round(state.loopStartSec * sampleRate),
        loopEnd: Math.round(state.loopEndSec * sampleRate)
      });
    }

    await readyPromise;

    el.trackName.textContent = name;
    el.timeTotal.textContent = formatTime(state.durationSec);
    el.btnExportWav.disabled = false;
    updateLoopUI();
    updateTrainerUI();
  }

  function buildWaveformPeaks(channels, length) {
    // Block size 256 samples (~5.8ms) for fast detail & overview rendering
    const blockSize = 256;
    const numBlocks = Math.ceil(length / blockSize);
    const peaks = new Float32Array(numBlocks * 2);
    const ch0 = channels[0];
    const ch1 = channels.length > 1 ? channels[1] : ch0;

    for (let b = 0; b < numBlocks; b++) {
      const start = b * blockSize;
      const end = Math.min(length, start + blockSize);
      let min = 1.0;
      let max = -1.0;
      for (let i = start; i < end; i++) {
        const s = 0.5 * (ch0[i] + ch1[i]);
        if (s < min) min = s;
        if (s > max) max = s;
      }
      peaks[b * 2] = min;
      peaks[b * 2 + 1] = max;
    }
    state.monoPeaks = {
      blockSize,
      numBlocks,
      data: peaks
    };
  }

  async function handleFileSelect(file) {
    if (!file) return;
    await setPlaying(false);
    await ensureAudioEngine();

    setLoadingOverlay(
      true,
      `Decoding "${file.name}"...`,
      'Decoding full audio track into memory before playback (just like 29a.ch)',
      28
    );
    el.trackName.textContent = `Decoding "${file.name}"...`;

    // Yield a frame so the loading overlay renders immediately
    await new Promise((r) => setTimeout(r, 25));

    try {
      const arrayBuffer = await file.arrayBuffer();
      setLoadingOverlay(
        true,
        `Decoding "${file.name}"...`,
        'Decompressing MP3/audio frames into PCM float buffers...',
        45
      );
      const audioBuffer = await state.audioCtx.decodeAudioData(arrayBuffer);
      await loadDecodedAudioBuffer(audioBuffer, file.name);
      setLoadingOverlay(false);
      await setPlaying(true);
    } catch (err) {
      console.error('Failed to decode audio file:', err);
      setLoadingOverlay(false);
      el.trackName.textContent = `Error decoding "${file.name}"`;
      alert('Could not decode this audio file. Please try an MP3, WAV, FLAC, OGG, or M4A file.');
    }
  }

  // --- Built-in Demo Track Generator (Smooth Musical Progression at A=440Hz) ---
  async function loadDemoTrack() {
    await setPlaying(false);
    await ensureAudioEngine();

    setLoadingOverlay(
      true,
      'Synthesizing Demo Track...',
      'Generating 16-second Am / G / F / E7 musical progression (A = 440Hz)',
      35
    );
    await new Promise((r) => setTimeout(r, 20));

    const sr = state.audioCtx.sampleRate;
    const durationSec = 16.0; // 8 bars at 120 BPM
    const length = Math.floor(sr * durationSec);
    const left = new Float32Array(length);
    const right = new Float32Array(length);

    // Classic progression: Am - G - F - E7 (2 seconds per chord)
    const chords = [
      { root: 110.0, notes: [220.0, 261.63, 329.63, 440.0], melody: [440.0, 523.25, 659.25, 523.25] },
      { root: 98.0,  notes: [196.0, 246.94, 293.66, 392.0], melody: [392.0, 493.88, 587.33, 493.88] },
      { root: 87.31, notes: [174.61, 220.0, 261.63, 349.23], melody: [349.23, 440.0, 523.25, 440.0] },
      { root: 82.41, notes: [164.81, 207.65, 246.94, 329.63], melody: [329.63, 415.30, 493.88, 415.30] }
    ];

    const beatSec = 0.5; // 120 BPM quarter note

    for (let i = 0; i < length; i++) {
      const t = i / sr;
      const barIdx = Math.floor(t / 2.0) % chords.length;
      const chord = chords[barIdx];
      const barTime = t % 2.0;
      const beatIdx = Math.floor(barTime / beatSec);
      const beatTime = barTime % beatSec;

      // Smooth crossfade envelope at chord boundaries so chords never click
      const barAttack = Math.min(1.0, barTime * 40.0);
      const barRelease = Math.min(1.0, (2.0 - barTime) * 30.0);
      const barWin = barAttack * barRelease;

      // 1. Warm Sustained Bass (Root + 2nd harmonic)
      const bassEnv = (0.35 + 0.65 * Math.exp(-barTime * 0.9)) * barWin;
      const bass =
        (0.36 * Math.sin(2 * Math.PI * chord.root * t) +
         0.14 * Math.sin(4 * Math.PI * chord.root * t)) *
        bassEnv;

      // 2. Warm Electric Piano / Organ Pad (continuous sustained harmony)
      let padL = 0;
      let padR = 0;
      const padEnv = (0.55 + 0.45 * Math.exp(-barTime * 0.6)) * barWin;
      for (let n = 0; n < chord.notes.length; n++) {
        const f = chord.notes[n];
        // Slight stereo chorus detune for lush sustained guitar/keys texture
        const vL = 0.11 * Math.sin(2 * Math.PI * f * t + 0.15 * Math.sin(2 * Math.PI * 1.8 * t + n));
        const vR = 0.11 * Math.sin(2 * Math.PI * f * t - 0.15 * Math.sin(2 * Math.PI * 1.8 * t + n));
        const h2 = 0.03 * Math.sin(4 * Math.PI * f * t);
        padL += vL + h2;
        padR += vR + h2;
      }
      padL *= padEnv;
      padR *= padEnv;

      // 3. Smooth Legato Lead Melody (Quarter notes with gentle attack & long sustain)
      const melFreq = chord.melody[beatIdx % chord.melody.length];
      const noteAttack = 0.5 * (1 - Math.cos(Math.PI * Math.min(1.0, beatTime * 35.0)));
      const noteRelease = Math.min(1.0, (beatSec - beatTime) * 35.0);
      const melEnv = noteAttack * noteRelease * Math.exp(-beatTime * 1.8);
      const vibrato = 0.25 * Math.sin(2 * Math.PI * 5.0 * t);
      const lead =
        (0.22 * Math.sin(2 * Math.PI * melFreq * t + vibrato) +
         0.08 * Math.sin(4 * Math.PI * melFreq * t) +
         0.03 * Math.sin(6 * Math.PI * melFreq * t)) *
        melEnv;

      left[i] = clamp(bass + padL + lead * 0.9, -0.92, 0.92);
      right[i] = clamp(bass + padR + lead * 1.05, -0.92, 0.92);
    }

    const demoBuffer = state.audioCtx.createBuffer(2, length, sr);
    demoBuffer.getChannelData(0).set(left);
    demoBuffer.getChannelData(1).set(right);

    await loadDecodedAudioBuffer(
      demoBuffer,
      'Demo Track — Am/G/F/E7 Practice Progression (120 BPM, A=440Hz)',
      { enabled: false, startSec: 0.0, endSec: 8.0 }
    );
    setLoadingOverlay(false);
    await setPlaying(true);
  }

  // --- Transport Controls ---
  async function setPlaying(play) {
    if (play && !state.channelData) {
      await loadDemoTrack();
      return;
    }
    if (!state.channelData) {
      state.playing = false;
      updatePlayButtonUI();
      return;
    }

    await ensureAudioEngine();
    state.playing = Boolean(play);
    state.lastPosUpdateMs = performance.now();

    if (state.usingWorklet && state.workletNode) {
      state.workletNode.port.postMessage({ type: 'setPlay', playing: state.playing });
    }
    sendToWorker({
      type: 'setPlay',
      playing: state.playing,
      needInitial: !state.usingWorklet && state.ringBuffer.available() < 8192
    });
    updatePlayButtonUI();
  }

  function updatePlayButtonUI() {
    if (state.playing) {
      el.btnPlay.innerHTML = '&#10074;&#10074; Pause';
    } else {
      el.btnPlay.innerHTML = '&#9654; Play';
    }
  }

  function seekToSeconds(sec, immediate = true) {
    if (!state.channelData) return;
    const clampedSec = clamp(sec, 0, state.durationSec);
    state.playbackSamples = Math.round(clampedSec * state.sampleRate);
    state.lastPosUpdateMs = performance.now();

    if (immediate) {
      if (state.seekSyncTimer) {
        clearTimeout(state.seekSyncTimer);
        state.seekSyncTimer = null;
      }
      state.pendingChunksRequest = false;
      sendToWorker({ type: 'seek', samplePos: state.playbackSamples });
    } else if (!state.seekSyncTimer) {
      state.seekSyncTimer = setTimeout(() => {
        state.seekSyncTimer = null;
        state.pendingChunksRequest = false;
        sendToWorker({ type: 'seek', samplePos: state.playbackSamples });
      }, 45);
    }
  }

  function getInterpolatedPlaybackSec() {
    if (!state.channelData || state.sampleRate <= 0) return 0;
    let sec = state.playbackSamples / state.sampleRate;
    if (state.playing && state.lastPosUpdateMs > 0) {
      const dt = Math.max(0, Math.min(0.15, (performance.now() - state.lastPosUpdateMs) / 1000));
      sec += dt * state.speed;
      if (state.loopEnabled && state.loopEndSec > state.loopStartSec + 0.05) {
        if (sec >= state.loopEndSec) {
          const len = state.loopEndSec - state.loopStartSec;
          sec = state.loopStartSec + ((sec - state.loopStartSec) % len);
        }
      } else {
        sec = Math.min(state.durationSec, sec);
      }
    }
    return clamp(sec, 0, state.durationSec);
  }

  // --- Speed / Pitch / Cents Controls ---
  function setSpeed(newSpeed) {
    state.speed = Math.round(clamp(newSpeed, 0.20, 2.00) * 100) / 100;
    el.speedSlider.value = state.speed.toFixed(2);
    el.speedBadge.textContent = `${state.speed.toFixed(2)}×`;
    const pct = Math.round(state.speed * 100);
    el.speedMeta.textContent =
      pct === 100 ? '100% (Original Speed)' : `${pct}% (${pct < 100 ? 'Slower' : 'Faster'})`;
    scheduleParamSync();
  }

  const SEMITONE_NAMES = {
    '-12': '1 Octave Down (-12 st)',
    '-11': 'Major 7th Down (-11 st)',
    '-10': 'Minor 7th Down (-10 st)',
    '-9': 'Major 6th Down (-9 st)',
    '-8': 'Minor 6th Down (-8 st)',
    '-7': 'Perfect 5th Down (-7 st)',
    '-6': 'Tritone Down (-6 st)',
    '-5': 'Perfect 4th Down (-5 st)',
    '-4': 'Major 3rd Down (-4 st)',
    '-3': 'Minor 3rd Down (-3 st)',
    '-2': 'D Standard / Whole Step Down (-2 st)',
    '-1': 'Eb Standard / Half Step Down (-1 st)',
    '0': 'Original Key (Standard)',
    '1': 'Half Step Up / Capo 1 (+1 st)',
    '2': 'Whole Step Up / Capo 2 (+2 st)',
    '3': 'Minor 3rd Up / Capo 3 (+3 st)',
    '4': 'Major 3rd Up / Capo 4 (+4 st)',
    '5': 'Perfect 4th Up / Capo 5 (+5 st)',
    '6': 'Tritone Up (+6 st)',
    '7': 'Perfect 5th Up (+7 st)',
    '8': 'Minor 6th Up (+8 st)',
    '9': 'Major 6th Up (+9 st)',
    '10': 'Minor 7th Up (+10 st)',
    '11': 'Major 7th Up (+11 st)',
    '12': '1 Octave Up (+12 st)'
  };

  function setPitchSemitones(st) {
    state.pitchSemitones = Math.round(clamp(st, -12, 12));
    el.pitchSlider.value = String(state.pitchSemitones);
    const sign = state.pitchSemitones > 0 ? '+' : '';
    el.pitchBadge.textContent = `${sign}${state.pitchSemitones} st`;
    el.pitchMeta.textContent =
      SEMITONE_NAMES[String(state.pitchSemitones)] || `${sign}${state.pitchSemitones} Semitones`;
    updateCentsReadouts();
    scheduleParamSync();
  }

  function setPitchCents(cents) {
    state.pitchCents = Math.round(clamp(cents, -100, 100));
    el.centsSlider.value = String(state.pitchCents);
    const sign = state.pitchCents > 0 ? '+' : '';
    el.centsBadge.textContent = `${sign}${state.pitchCents} c`;
    updateCentsReadouts();
    scheduleParamSync();
  }

  function updateCentsReadouts() {
    const sourceA4 = 440.0 * Math.pow(2, -state.pitchCents / 1200.0);
    const totalRatio = Math.pow(2, (state.pitchSemitones + state.pitchCents / 100.0) / 12.0);
    if (state.pitchCents === 0) {
      el.centsSourceHz.textContent = 'Source A4: 440.0 Hz (Standard)';
    } else {
      el.centsSourceHz.textContent = `Corrects ${sourceA4.toFixed(1)} Hz source → 440.0 Hz`;
    }
    el.centsTotalRatio.textContent = `Ratio: ${totalRatio.toFixed(4)}×`;
  }

  // --- Looping & Saved Loops ---
  function setLoopIn(sec) {
    if (!state.channelData) return;
    state.loopStartSec = clamp(sec, 0, state.durationSec);
    if (state.loopEndSec <= state.loopStartSec + 0.05) {
      state.loopEndSec = Math.min(state.durationSec, state.loopStartSec + 4.0);
    }
    syncLoopToEngine();
    updateLoopUI();
  }

  function setLoopOut(sec) {
    if (!state.channelData) return;
    const target = clamp(sec, 0, state.durationSec);
    if (target <= state.loopStartSec + 0.05) {
      state.loopStartSec = Math.max(0, target - 2.0);
    }
    state.loopEndSec = target;
    state.loopEnabled = true;
    state.trainerRepCount = 0;
    syncLoopToEngine();
    updateLoopUI();
    updateTrainerUI();
  }

  function toggleLoop() {
    if (!state.channelData) return;
    if (!state.loopEnabled && state.loopEndSec <= state.loopStartSec + 0.05) {
      const curSec = getInterpolatedPlaybackSec();
      state.loopStartSec = curSec;
      state.loopEndSec = Math.min(state.durationSec, curSec + 4.0);
    }
    state.loopEnabled = !state.loopEnabled;
    state.trainerRepCount = 0;
    syncLoopToEngine();
    updateLoopUI();
    updateTrainerUI();
  }

  function clearLoop() {
    state.loopEnabled = false;
    state.loopStartSec = 0;
    state.loopEndSec = 0;
    state.trainerRepCount = 0;
    syncLoopToEngine();
    updateLoopUI();
    updateTrainerUI();
  }

  function updateLoopUI() {
    const hasValidRange = state.loopEndSec > state.loopStartSec + 0.05;
    if (state.loopEnabled && hasValidRange) {
      const len = state.loopEndSec - state.loopStartSec;
      el.loopReadout.textContent = `LOOP: ${formatTime(state.loopStartSec)} – ${formatTime(state.loopEndSec)} (${len.toFixed(2)}s)`;
      el.btnLoopToggle.textContent = 'Loop: ON';
      el.btnLoopToggle.classList.add('active');
    } else if (hasValidRange) {
      el.loopReadout.textContent = `LOOP OFF [${formatTime(state.loopStartSec)} – ${formatTime(state.loopEndSec)}]`;
      el.btnLoopToggle.textContent = 'Loop: OFF';
      el.btnLoopToggle.classList.remove('active');
    } else {
      el.loopReadout.textContent = 'LOOP: OFF';
      el.btnLoopToggle.textContent = 'Loop: OFF';
      el.btnLoopToggle.classList.remove('active');
    }
  }

  // --- Saved Loops (Bookmark Riffs / Solos) ---
  function getTrackStorageKey() {
    return `audiostretch_loops_${state.trackName}_${Math.round(state.durationSec)}`;
  }

  function loadSavedLoopsForTrack() {
    try {
      const raw = localStorage.getItem(getTrackStorageKey());
      state.savedLoops = raw ? JSON.parse(raw) : [];
    } catch {
      state.savedLoops = [];
    }
    renderSavedLoops();
  }

  function persistSavedLoops() {
    try {
      localStorage.setItem(getTrackStorageKey(), JSON.stringify(state.savedLoops));
    } catch {
      // Ignore storage quota errors
    }
    renderSavedLoops();
  }

  function saveCurrentLoop() {
    if (!state.channelData) return;
    if (state.loopEndSec <= state.loopStartSec + 0.05) {
      alert('Set a Loop In [A] and Loop Out [B] region first before saving.');
      return;
    }
    const defaultLabel = `Loop ${state.savedLoops.length + 1}`;
    const label = prompt('Name this practice loop (e.g. "Intro Riff", "Verse", "Solo Lick"):', defaultLabel);
    if (label === null) return;
    state.savedLoops.push({
      name: label.trim() || defaultLabel,
      start: state.loopStartSec,
      end: state.loopEndSec
    });
    persistSavedLoops();
  }

  function recallSavedLoop(index) {
    const item = state.savedLoops[index];
    if (!item) return;
    state.loopStartSec = clamp(item.start, 0, state.durationSec);
    state.loopEndSec = clamp(item.end, 0, state.durationSec);
    state.loopEnabled = true;
    state.trainerRepCount = 0;
    syncLoopToEngine();
    seekToSeconds(state.loopStartSec, true);
    updateLoopUI();
    updateTrainerUI();
  }

  function renderSavedLoops() {
    el.savedLoopsList.innerHTML = '';
    if (state.savedLoops.length === 0) {
      const hint = document.createElement('span');
      hint.style.fontSize = '0.76rem';
      hint.style.color = 'var(--text-muted)';
      hint.textContent =
        'Set an A–B loop and click "+ Save Current Loop" to bookmark riffs, verses, or solos.';
      el.savedLoopsList.appendChild(hint);
      return;
    }

    state.savedLoops.forEach((loop, idx) => {
      const chip = document.createElement('div');
      chip.className = 'loop-chip';
      chip.title = `Click or press ${idx + 1} to jump to ${loop.name} (${formatTime(loop.start)} - ${formatTime(loop.end)})`;

      const label = document.createElement('span');
      label.textContent = `[${idx + 1}] ${loop.name} (${formatTime(loop.start)}–${formatTime(loop.end)})`;
      chip.appendChild(label);

      const del = document.createElement('span');
      del.className = 'loop-chip-del';
      del.textContent = '×';
      del.title = 'Delete saved loop';
      del.addEventListener('click', (e) => {
        e.stopPropagation();
        state.savedLoops.splice(idx, 1);
        persistSavedLoops();
      });
      chip.appendChild(del);

      chip.addEventListener('click', () => recallSavedLoop(idx));
      el.savedLoopsList.appendChild(chip);
    });
  }

  // --- Speed Trainer (Auto-Ramp on Loop Wrap) ---
  function onLoopWrapped() {
    state.trainerRepCount++;
    if (state.trainerEnabled) {
      const every = Math.max(1, parseInt(el.trainerEvery.value, 10) || 4);
      const stepPct = Math.max(1, parseInt(el.trainerStep.value, 10) || 2);
      const maxPct = clamp(parseInt(el.trainerMax.value, 10) || 100, 20, 200);

      if (state.trainerRepCount % every === 0) {
        const nextSpeed = Math.min(maxPct / 100.0, state.speed + stepPct / 100.0);
        setSpeed(nextSpeed);
      }
    }
    updateTrainerUI();
  }

  function updateTrainerUI() {
    const every = Math.max(1, parseInt(el.trainerEvery.value, 10) || 4);
    el.btnTrainerToggle.textContent = state.trainerEnabled ? 'Trainer: ON' : 'Trainer: OFF';
    el.btnTrainerToggle.classList.toggle('btn-primary', state.trainerEnabled);
    if (state.trainerEnabled) {
      const repInCycle = (state.trainerRepCount % every) + 1;
      el.trainerStatus.textContent = `Rep ${repInCycle}/${every} (Total: ${state.trainerRepCount})`;
    } else {
      el.trainerStatus.textContent = `Loops: ${state.trainerRepCount}`;
    }
  }

  // --- 440Hz Ear-Match Reference Tone ---
  async function toggleReferenceTone(forceState) {
    await ensureAudioEngine();
    const nextState = typeof forceState === 'boolean' ? forceState : !state.refToneActive;
    state.refToneActive = nextState;

    if (state.refToneActive) {
      const freq = parseFloat(el.refNoteSelect.value) || 220.0;
      const ctx = state.audioCtx;
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = 'triangle';
      osc.frequency.setValueAtTime(freq, ctx.currentTime);
      gain.gain.setValueAtTime(0.001, ctx.currentTime);
      gain.gain.exponentialRampToValueAtTime(0.15, ctx.currentTime + 0.04);

      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start();

      state.refOsc = osc;
      state.refGain = gain;
      el.btnRefTone.textContent = '♫ Tone: ON';
      el.btnRefTone.classList.add('playing');
    } else {
      if (state.refOsc && state.refGain && state.audioCtx) {
        const now = state.audioCtx.currentTime;
        try {
          state.refGain.gain.setValueAtTime(state.refGain.gain.value, now);
          state.refGain.gain.exponentialRampToValueAtTime(0.0001, now + 0.04);
          state.refOsc.stop(now + 0.05);
        } catch {
          // Ignore if already stopped
        }
      }
      state.refOsc = null;
      state.refGain = null;
      el.btnRefTone.textContent = '♫ Tone: OFF';
      el.btnRefTone.classList.remove('playing');
    }
  }

  // --- Offline WAV Export ---
  async function exportStretchedWav() {
    if (!state.channelData) return;
    const exportLoopOnly =
      state.loopEnabled && state.loopEndSec > state.loopStartSec + 0.05;

    const startSample = exportLoopOnly
      ? Math.floor(state.loopStartSec * state.sampleRate)
      : 0;
    const endSample = exportLoopOnly
      ? Math.min(state.durationSamples, Math.ceil(state.loopEndSec * state.sampleRate))
      : state.durationSamples;

    const sourceSliceLen = endSample - startSample;
    if (sourceSliceLen <= 0) return;

    const speed = state.speed;
    const outFrames = Math.ceil(sourceSliceLen / speed);
    const sr = state.sampleRate;

    el.btnExportWav.disabled = true;
    const originalText = el.btnExportWav.textContent;
    el.btnExportWav.textContent = 'Rendering WAV...';

    await new Promise((r) => setTimeout(r, 20));

    try {
      const slicedChannels = state.channelData.map((ch) =>
        ch.subarray(startSample, endSample)
      );

      const offlineEngine = new TimeStretchEngine(slicedChannels.length, state.fftSize);
      offlineEngine.setAudioBuffers(slicedChannels, sr);
      offlineEngine.speed = state.speed;
      offlineEngine.pitchSemitones = state.pitchSemitones;
      offlineEngine.pitchCents = state.pitchCents;
      offlineEngine.loopEnabled = false;
      offlineEngine.playing = true;

      const outL = new Float32Array(outFrames);
      const outR = new Float32Array(outFrames);
      const chunk = 4096;
      const bufL = new Float32Array(chunk);
      const bufR = new Float32Array(chunk);

      for (let offset = 0; offset < outFrames; offset += chunk) {
        const count = Math.min(chunk, outFrames - offset);
        offlineEngine.process(
          [bufL.subarray(0, count), bufR.subarray(0, count)],
          count
        );
        outL.set(bufL.subarray(0, count), offset);
        outR.set(bufR.subarray(0, count), offset);
      }

      const wavBlob = encodeStereoWAV(outL, outR, sr);
      const url = URL.createObjectURL(wavBlob);
      const a = document.createElement('a');
      const baseName = state.trackName.replace(/\.[^/.]+$/, '') || 'audiostretch';
      const suffix = `_${Math.round(state.speed * 100)}pct_${state.pitchSemitones}st_${state.pitchCents}c`;
      a.href = url;
      a.download = `${baseName}${suffix}.wav`;
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 5000);
    } finally {
      el.btnExportWav.disabled = false;
      el.btnExportWav.textContent = originalText;
    }
  }

  function encodeStereoWAV(left, right, sampleRate) {
    const numFrames = left.length;
    const numChannels = 2;
    const bytesPerSample = 2; // 16-bit PCM
    const dataBytes = numFrames * numChannels * bytesPerSample;
    const buffer = new ArrayBuffer(44 + dataBytes);
    const view = new DataView(buffer);

    function writeAscii(offset, str) {
      for (let i = 0; i < str.length; i++) {
        view.setUint8(offset + i, str.charCodeAt(i));
      }
    }

    writeAscii(0, 'RIFF');
    view.setUint32(4, 36 + dataBytes, true);
    writeAscii(8, 'WAVE');
    writeAscii(12, 'fmt ');
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);
    view.setUint16(22, numChannels, true);
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * numChannels * bytesPerSample, true);
    view.setUint16(32, numChannels * bytesPerSample, true);
    view.setUint16(34, 16, true);
    writeAscii(36, 'data');
    view.setUint32(40, dataBytes, true);

    let offset = 44;
    for (let i = 0; i < numFrames; i++) {
      const sL = clamp(left[i], -1, 1);
      const sR = clamp(right[i], -1, 1);
      view.setInt16(offset, sL < 0 ? sL * 0x8000 : sL * 0x7fff, true);
      view.setInt16(offset + 2, sR < 0 ? sR * 0x8000 : sR * 0x7fff, true);
      offset += 4;
    }

    return new Blob([buffer], { type: 'audio/wav' });
  }

  // --- High-Performance Dual Waveform Canvas Rendering (Offscreen Cached) ---
  function updateCanvasMetrics() {
    const dpr = window.devicePixelRatio || 1;

    const rOver = el.canvasOverview.getBoundingClientRect();
    const wOver = Math.max(1, Math.floor(rOver.width * dpr));
    const hOver = Math.max(1, Math.floor(rOver.height * dpr));
    if (el.canvasOverview.width !== wOver || el.canvasOverview.height !== hOver) {
      el.canvasOverview.width = wOver;
      el.canvasOverview.height = hOver;
      state.overviewSize = { w: wOver, h: hOver, dpr };
      state.overviewStaticDirty = true;
    }

    const rDet = el.canvasDetail.getBoundingClientRect();
    const wDet = Math.max(1, Math.floor(rDet.width * dpr));
    const hDet = Math.max(1, Math.floor(rDet.height * dpr));
    if (el.canvasDetail.width !== wDet || el.canvasDetail.height !== hDet) {
      el.canvasDetail.width = wDet;
      el.canvasDetail.height = hDet;
      state.detailSize = { w: wDet, h: hDet, dpr };
    }
  }

  function rebuildOverviewStaticCache() {
    const { w, h } = state.overviewSize;
    if (w <= 0 || h <= 0) return;

    const off = state.overviewStaticCanvas;
    off.width = w;
    off.height = h;
    const ctx = off.getContext('2d');
    ctx.clearRect(0, 0, w, h);

    if (!state.monoPeaks || state.durationSec <= 0) {
      state.overviewStaticDirty = false;
      return;
    }

    const peaks = state.monoPeaks.data;
    const numBlocks = state.monoPeaks.numBlocks;
    const midY = h * 0.5;
    const amp = h * 0.45;

    ctx.fillStyle = '#3b4a5e';
    ctx.beginPath();
    for (let x = 0; x < w; x++) {
      const b0 = Math.floor((x / w) * numBlocks);
      const b1 = Math.max(b0 + 1, Math.floor(((x + 1) / w) * numBlocks));
      let min = 1.0;
      let max = -1.0;
      for (let b = b0; b < b1 && b < numBlocks; b++) {
        const pMin = peaks[b * 2];
        const pMax = peaks[b * 2 + 1];
        if (pMin < min) min = pMin;
        if (pMax > max) max = pMax;
      }
      const yTop = midY - max * amp;
      const yBot = midY - min * amp;
      ctx.rect(x, yTop, 1, Math.max(1, yBot - yTop));
    }
    ctx.fill();
    state.overviewStaticDirty = false;
  }

  function drawOverviewCanvas(curSec) {
    if (state.overviewSize.w === 0) updateCanvasMetrics();
    const { w, h, dpr } = state.overviewSize;
    const ctx = el.canvasOverview.getContext('2d');
    ctx.clearRect(0, 0, w, h);

    if (!state.monoPeaks || state.durationSec <= 0) {
      ctx.fillStyle = '#636c76';
      ctx.font = `${12 * dpr}px sans-serif`;
      ctx.textAlign = 'center';
      ctx.fillText(
        'Drop an audio file anywhere or click "Load Demo Track"',
        w / 2,
        h / 2 + 4 * dpr
      );
      return;
    }

    if (state.overviewStaticDirty) {
      rebuildOverviewStaticCache();
    }
    ctx.drawImage(state.overviewStaticCanvas, 0, 0);

    // Highlight A-B loop region
    if (state.loopEndSec > state.loopStartSec + 0.05) {
      const xA = (state.loopStartSec / state.durationSec) * w;
      const xB = (state.loopEndSec / state.durationSec) * w;
      ctx.fillStyle = state.loopEnabled
        ? 'rgba(245, 158, 11, 0.25)'
        : 'rgba(245, 158, 11, 0.10)';
      ctx.fillRect(xA, 0, Math.max(2, xB - xA), h);

      ctx.fillStyle = '#f59e0b';
      ctx.fillRect(xA, 0, 2 * dpr, h);
      ctx.fillRect(xB - 2 * dpr, 0, 2 * dpr, h);
    }

    // Current detail viewport box
    const halfSpan = state.zoomSpanSec * 0.5;
    const viewX0 = ((curSec - halfSpan) / state.durationSec) * w;
    const viewX1 = ((curSec + halfSpan) / state.durationSec) * w;
    ctx.strokeStyle = 'rgba(45, 212, 191, 0.45)';
    ctx.lineWidth = 1 * dpr;
    ctx.strokeRect(viewX0, 1, viewX1 - viewX0, h - 2);

    // Playhead line
    const playX = (curSec / state.durationSec) * w;
    ctx.fillStyle = '#2dd4bf';
    ctx.fillRect(playX - 1 * dpr, 0, 2 * dpr, h);
  }

  function drawDetailCanvas(curSec) {
    if (state.detailSize.w === 0) updateCanvasMetrics();
    const { w, h, dpr } = state.detailSize;
    const ctx = el.canvasDetail.getContext('2d');
    ctx.clearRect(0, 0, w, h);

    // Center line
    const midY = h * 0.54;
    ctx.strokeStyle = '#18202c';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, midY);
    ctx.lineTo(w, midY);
    ctx.stroke();

    if (!state.monoPeaks || state.durationSec <= 0) {
      return;
    }

    const spanSec = state.zoomSpanSec;
    const startSec = curSec - spanSec * 0.5;
    const endSec = curSec + spanSec * 0.5;

    // 1. Draw Time Grid Lines
    const stepSec = spanSec <= 6 ? 0.5 : spanSec <= 16 ? 1.0 : spanSec <= 35 ? 2.0 : 5.0;
    const firstTick = Math.ceil(Math.max(0, startSec) / stepSec) * stepSec;
    ctx.fillStyle = '#636c76';
    ctx.strokeStyle = '#151c26';
    ctx.font = `${10 * dpr}px monospace`;
    ctx.textAlign = 'center';

    ctx.beginPath();
    for (let t = firstTick; t <= Math.min(state.durationSec, endSec); t += stepSec) {
      const x = ((t - startSec) / spanSec) * w;
      ctx.moveTo(x, 18 * dpr);
      ctx.lineTo(x, h);
      ctx.fillText(formatTime(t), x, 12 * dpr);
    }
    ctx.stroke();

    // 2. Draw Shaded Loop Region & [A] / [B] Handles
    const hasLoopRange = state.loopEndSec > state.loopStartSec + 0.05;
    let xA = -100;
    let xB = -100;
    if (hasLoopRange) {
      xA = ((state.loopStartSec - startSec) / spanSec) * w;
      xB = ((state.loopEndSec - startSec) / spanSec) * w;

      ctx.fillStyle = state.loopEnabled
        ? 'rgba(245, 158, 11, 0.15)'
        : 'rgba(245, 158, 11, 0.06)';
      ctx.fillRect(xA, 0, xB - xA, h);
    }

    // 3. Draw Zoomed Waveform Peaks (Batched into 2 paths instead of 2000 fillRect calls)
    const peaks = state.monoPeaks.data;
    const blockSize = state.monoPeaks.blockSize;
    const numBlocks = state.monoPeaks.numBlocks;
    const sr = state.sampleRate;
    const amp = h * 0.40;
    const minBarH = 1.5 * dpr;

    // Step by dpr pixels so HiDPI screens don't do redundant sub-pixel work
    const stepPx = Math.max(1, Math.round(dpr));
    const pathNormal = new Path2D();
    const pathLoop = new Path2D();
    let hasLoopBars = false;

    for (let x = 0; x < w; x += stepPx) {
      const t0 = startSec + (x / w) * spanSec;
      const t1 = startSec + ((x + stepPx) / w) * spanSec;
      if (t1 < 0 || t0 >= state.durationSec) continue;

      const s0 = Math.max(0, Math.floor(t0 * sr));
      const s1 = Math.min(state.durationSamples - 1, Math.ceil(t1 * sr));
      const b0 = Math.floor(s0 / blockSize);
      const b1 = Math.max(b0 + 1, Math.ceil(s1 / blockSize));

      let min = 1.0;
      let max = -1.0;
      // Stride if zoomed way out so inner loop never exceeds 32 iterations per column
      const stride = Math.max(1, Math.floor((b1 - b0) / 32));
      for (let b = b0; b < b1 && b < numBlocks; b += stride) {
        const pMin = peaks[b * 2];
        const pMax = peaks[b * 2 + 1];
        if (pMin < min) min = pMin;
        if (pMax > max) max = pMax;
      }

      const yTop = midY - max * amp;
      const yBot = midY - min * amp;
      const barH = Math.max(minBarH, yBot - yTop);

      if (state.loopEnabled && t0 >= state.loopStartSec && t0 <= state.loopEndSec) {
        pathLoop.rect(x, yTop, stepPx, barH);
        hasLoopBars = true;
      } else {
        pathNormal.rect(x, yTop, stepPx, barH);
      }
    }

    ctx.fillStyle = '#2dd4bf';
    ctx.fill(pathNormal);
    if (hasLoopBars) {
      ctx.fillStyle = '#fbbf24';
      ctx.fill(pathLoop);
    }

    // Draw Loop In [A] and Out [B] flags on top of waveform
    if (hasLoopRange) {
      ctx.fillStyle = '#f59e0b';
      ctx.fillRect(xA - 1 * dpr, 0, 2 * dpr, h);
      ctx.fillRect(xA, 0, 26 * dpr, 18 * dpr);
      ctx.fillStyle = '#1b1102';
      ctx.font = `bold ${10 * dpr}px monospace`;
      ctx.fillText('A', xA + 13 * dpr, 13 * dpr);

      ctx.fillStyle = '#f59e0b';
      ctx.fillRect(xB - 1 * dpr, 0, 2 * dpr, h);
      ctx.fillRect(xB - 26 * dpr, 0, 26 * dpr, 18 * dpr);
      ctx.fillStyle = '#1b1102';
      ctx.fillText('B', xB - 13 * dpr, 13 * dpr);
    }

    // 4. Center Playhead Cursor
    const centerX = w * 0.5;
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(centerX - 1 * dpr, 0, 2 * dpr, h);
  }

  // --- Animation Loop ---
  function renderFrame() {
    const curSec = getInterpolatedPlaybackSec();
    if (state.channelData) {
      el.timeCurrent.textContent = formatTime(curSec);
    }
    drawOverviewCanvas(curSec);
    drawDetailCanvas(curSec);
    requestAnimationFrame(renderFrame);
  }

  // --- Interactive Waveform Mouse/Touch Events ---
  function setupWaveformInteractions() {
    window.addEventListener('resize', () => {
      updateCanvasMetrics();
    });

    // 1. Overview Canvas: Click/Drag to seek anywhere
    let overviewDragging = false;
    const seekFromOverviewEvent = (e, immediate) => {
      if (!state.channelData) return;
      const rect = el.canvasOverview.getBoundingClientRect();
      const ratio = clamp((e.clientX - rect.left) / rect.width, 0, 1);
      seekToSeconds(ratio * state.durationSec, immediate);
    };

    el.canvasOverview.addEventListener('pointerdown', (e) => {
      overviewDragging = true;
      el.canvasOverview.setPointerCapture(e.pointerId);
      seekFromOverviewEvent(e, true);
    });
    el.canvasOverview.addEventListener('pointermove', (e) => {
      if (overviewDragging) seekFromOverviewEvent(e, false);
    });
    el.canvasOverview.addEventListener('pointerup', (e) => {
      if (overviewDragging) {
        seekFromOverviewEvent(e, true);
        overviewDragging = false;
      }
    });

    // 2. Detail Canvas:
    let detailMode = null; // 'scrub' | 'handleA' | 'handleB' | 'drawLoop'
    let dragStartX = 0;
    let dragStartPlaySec = 0;
    let drawLoopAnchorSec = 0;

    const clientXToDetailSec = (clientX, refPlaySec) => {
      const rect = el.canvasDetail.getBoundingClientRect();
      const normX = (clientX - rect.left) / rect.width;
      const startSec = refPlaySec - state.zoomSpanSec * 0.5;
      return clamp(startSec + normX * state.zoomSpanSec, 0, state.durationSec);
    };

    el.canvasDetail.addEventListener('pointerdown', (e) => {
      if (!state.channelData) return;
      el.canvasDetail.setPointerCapture(e.pointerId);
      const rect = el.canvasDetail.getBoundingClientRect();
      const x = e.clientX - rect.left;
      const y = e.clientY - rect.top;
      const curSec = getInterpolatedPlaybackSec();
      const startSec = curSec - state.zoomSpanSec * 0.5;

      // Check proximity to Loop A or B handle
      if (state.loopEndSec > state.loopStartSec + 0.05) {
        const xA = ((state.loopStartSec - startSec) / state.zoomSpanSec) * rect.width;
        const xB = ((state.loopEndSec - startSec) / state.zoomSpanSec) * rect.width;
        if (Math.abs(x - xA) < 18) {
          detailMode = 'handleA';
          return;
        }
        if (Math.abs(x - xB) < 18) {
          detailMode = 'handleB';
          return;
        }
      }

      if (e.shiftKey || y < 22) {
        detailMode = 'drawLoop';
        drawLoopAnchorSec = clientXToDetailSec(e.clientX, curSec);
        state.loopStartSec = drawLoopAnchorSec;
        state.loopEndSec = drawLoopAnchorSec + 0.1;
        state.loopEnabled = true;
        updateLoopUI();
      } else {
        detailMode = 'scrub';
        dragStartX = e.clientX;
        dragStartPlaySec = curSec;
      }
    });

    el.canvasDetail.addEventListener('pointermove', (e) => {
      if (!detailMode || !state.channelData) return;
      const rect = el.canvasDetail.getBoundingClientRect();
      const curSec = getInterpolatedPlaybackSec();

      if (detailMode === 'scrub') {
        const dx = e.clientX - dragStartX;
        const dt = (dx / rect.width) * state.zoomSpanSec;
        seekToSeconds(dragStartPlaySec - dt, false);
      } else if (detailMode === 'handleA') {
        const t = clientXToDetailSec(e.clientX, curSec);
        state.loopStartSec = Math.min(t, state.loopEndSec - 0.1);
        updateLoopUI();
      } else if (detailMode === 'handleB') {
        const t = clientXToDetailSec(e.clientX, curSec);
        state.loopEndSec = Math.max(t, state.loopStartSec + 0.1);
        updateLoopUI();
      } else if (detailMode === 'drawLoop') {
        const t = clientXToDetailSec(e.clientX, curSec);
        state.loopStartSec = Math.min(drawLoopAnchorSec, t);
        state.loopEndSec = Math.max(drawLoopAnchorSec + 0.1, t);
        updateLoopUI();
      }
    });

    el.canvasDetail.addEventListener('pointerup', () => {
      if (detailMode === 'handleA' || detailMode === 'handleB' || detailMode === 'drawLoop') {
        syncLoopToEngine();
      } else if (detailMode === 'scrub') {
        seekToSeconds(state.playbackSamples / state.sampleRate, true);
      }
      detailMode = null;
    });

    // Mouse wheel on detail waveform zooms in/out
    el.canvasDetail.addEventListener(
      'wheel',
      (e) => {
        e.preventDefault();
        const factor = e.deltaY > 0 ? 1.25 : 0.8;
        setZoomSpan(state.zoomSpanSec * factor);
      },
      { passive: false }
    );
  }

  function setZoomSpan(sec) {
    state.zoomSpanSec = Math.round(clamp(sec, 2.0, 60.0) * 10) / 10;
    el.zoomLabel.textContent = `${state.zoomSpanSec}s view`;
  }

  // --- Event Listeners Setup ---
  function bindUIEvents() {
    el.btnOpenFile.addEventListener('click', () => el.fileInput.click());
    el.fileInput.addEventListener('change', (e) => {
      if (e.target.files && e.target.files[0]) {
        handleFileSelect(e.target.files[0]);
      }
    });
    el.btnDemoTrack.addEventListener('click', () => loadDemoTrack());
    el.btnExportWav.addEventListener('click', () => exportStretchedWav());

    el.fftSizeSelect.addEventListener('change', () => {
      state.fftSize = parseInt(el.fftSizeSelect.value, 10) || 4096;
      state.pendingChunksRequest = false;
      sendToWorker({
        type: 'setFFTSize',
        fftSize: state.fftSize,
        currentSamplePos: state.playbackSamples
      });
    });

    // Global Drag & Drop
    window.addEventListener('dragover', (e) => {
      e.preventDefault();
      el.dropOverlay.classList.add('active');
    });
    window.addEventListener('dragleave', (e) => {
      if (e.target === el.dropOverlay || e.clientX <= 0 || e.clientY <= 0) {
        el.dropOverlay.classList.remove('active');
      }
    });
    window.addEventListener('drop', (e) => {
      e.preventDefault();
      el.dropOverlay.classList.remove('active');
      if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0]) {
        handleFileSelect(e.dataTransfer.files[0]);
      }
    });

    // Zoom buttons
    el.btnZoomIn.addEventListener('click', () => setZoomSpan(state.zoomSpanSec * 0.75));
    el.btnZoomOut.addEventListener('click', () => setZoomSpan(state.zoomSpanSec * 1.33));

    // Transport buttons
    el.btnPlay.addEventListener('click', () => setPlaying(!state.playing));
    el.btnRestart.addEventListener('click', () => {
      if (state.loopEnabled && state.loopEndSec > state.loopStartSec + 0.05) {
        seekToSeconds(state.loopStartSec, true);
      } else {
        seekToSeconds(0, true);
      }
    });
    el.btnSeekBack.addEventListener('click', () => {
      seekToSeconds(getInterpolatedPlaybackSec() - 5.0, true);
    });
    el.btnSeekFwd.addEventListener('click', () => {
      seekToSeconds(getInterpolatedPlaybackSec() + 5.0, true);
    });

    // Loop buttons
    el.btnSetIn.addEventListener('click', () => {
      setLoopIn(getInterpolatedPlaybackSec());
    });
    el.btnSetOut.addEventListener('click', () => {
      setLoopOut(getInterpolatedPlaybackSec());
    });
    el.btnLoopToggle.addEventListener('click', () => toggleLoop());
    el.btnLoopClear.addEventListener('click', () => clearLoop());

    el.btnLoopHalf.addEventListener('click', () => {
      const len = state.loopEndSec - state.loopStartSec;
      if (len > 0.2) {
        state.loopEndSec = state.loopStartSec + len * 0.5;
        syncLoopToEngine();
        updateLoopUI();
      }
    });
    el.btnLoopDouble.addEventListener('click', () => {
      const len = state.loopEndSec - state.loopStartSec;
      if (len > 0.05) {
        state.loopEndSec = Math.min(state.durationSec, state.loopStartSec + len * 2.0);
        syncLoopToEngine();
        updateLoopUI();
      }
    });
    el.btnLoopShiftLeft.addEventListener('click', () => {
      const len = state.loopEndSec - state.loopStartSec;
      if (len > 0.05) {
        const shift = Math.min(state.loopStartSec, len * 0.25);
        state.loopStartSec -= shift;
        state.loopEndSec -= shift;
        syncLoopToEngine();
        updateLoopUI();
      }
    });
    el.btnLoopShiftRight.addEventListener('click', () => {
      const len = state.loopEndSec - state.loopStartSec;
      if (len > 0.05) {
        const shift = Math.min(state.durationSec - state.loopEndSec, len * 0.25);
        state.loopStartSec += shift;
        state.loopEndSec += shift;
        syncLoopToEngine();
        updateLoopUI();
      }
    });

    el.btnSaveLoop.addEventListener('click', () => saveCurrentLoop());

    // Speed Trainer
    el.btnTrainerToggle.addEventListener('click', () => {
      state.trainerEnabled = !state.trainerEnabled;
      state.trainerRepCount = 0;
      updateTrainerUI();
    });

    // Sliders & Preset Buttons
    el.speedSlider.addEventListener('input', () => setSpeed(parseFloat(el.speedSlider.value)));
    el.speedSlider.addEventListener('dblclick', () => setSpeed(1.0));
    document.querySelectorAll('[data-speed-delta]').forEach((btn) => {
      btn.addEventListener('click', () => {
        setSpeed(state.speed + parseFloat(btn.getAttribute('data-speed-delta')));
      });
    });
    document.querySelectorAll('[data-speed-set]').forEach((btn) => {
      btn.addEventListener('click', () => {
        setSpeed(parseFloat(btn.getAttribute('data-speed-set')));
      });
    });

    el.pitchSlider.addEventListener('input', () => setPitchSemitones(parseInt(el.pitchSlider.value, 10)));
    el.pitchSlider.addEventListener('dblclick', () => setPitchSemitones(0));
    document.querySelectorAll('[data-pitch-delta]').forEach((btn) => {
      btn.addEventListener('click', () => {
        setPitchSemitones(state.pitchSemitones + parseInt(btn.getAttribute('data-pitch-delta'), 10));
      });
    });
    document.querySelectorAll('[data-pitch-set]').forEach((btn) => {
      btn.addEventListener('click', () => {
        setPitchSemitones(parseInt(btn.getAttribute('data-pitch-set'), 10));
      });
    });

    el.centsSlider.addEventListener('input', () => setPitchCents(parseInt(el.centsSlider.value, 10)));
    el.centsSlider.addEventListener('dblclick', () => setPitchCents(0));
    document.querySelectorAll('[data-cents-delta]').forEach((btn) => {
      btn.addEventListener('click', () => {
        setPitchCents(state.pitchCents + parseInt(btn.getAttribute('data-cents-delta'), 10));
      });
    });
    document.querySelectorAll('[data-cents-set]').forEach((btn) => {
      btn.addEventListener('click', () => {
        setPitchCents(parseInt(btn.getAttribute('data-cents-set'), 10));
      });
    });

    // 440Hz Reference Tone
    el.btnRefTone.addEventListener('click', () => toggleReferenceTone());
    el.refNoteSelect.addEventListener('change', () => {
      if (state.refToneActive && state.refOsc && state.audioCtx) {
        const freq = parseFloat(el.refNoteSelect.value) || 220.0;
        state.refOsc.frequency.setValueAtTime(freq, state.audioCtx.currentTime);
      }
    });

    // Keyboard Shortcuts
    window.addEventListener('keydown', (e) => {
      if (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT') return;
      const key = e.key.toLowerCase();

      if (e.code === 'Space') {
        e.preventDefault();
        setPlaying(!state.playing);
      } else if (key === 'i' || key === '[') {
        e.preventDefault();
        setLoopIn(getInterpolatedPlaybackSec());
      } else if (key === 'o' || key === ']') {
        e.preventDefault();
        setLoopOut(getInterpolatedPlaybackSec());
      } else if (key === 'l') {
        e.preventDefault();
        toggleLoop();
      } else if (key === 'w' || e.code === 'Backspace') {
        e.preventDefault();
        if (state.loopEnabled && state.loopEndSec > state.loopStartSec + 0.05) {
          seekToSeconds(state.loopStartSec, true);
        } else {
          seekToSeconds(0, true);
        }
      } else if (e.code === 'ArrowLeft') {
        e.preventDefault();
        seekToSeconds(getInterpolatedPlaybackSec() - 5.0, true);
      } else if (e.code === 'ArrowRight') {
        e.preventDefault();
        seekToSeconds(getInterpolatedPlaybackSec() + 5.0, true);
      } else if (e.code === 'ArrowUp') {
        e.preventDefault();
        setSpeed(state.speed + 0.05);
      } else if (e.code === 'ArrowDown') {
        e.preventDefault();
        setSpeed(state.speed - 0.05);
      } else if (key >= '1' && key <= '9') {
        const idx = parseInt(key, 10) - 1;
        if (state.savedLoops[idx]) {
          e.preventDefault();
          recallSavedLoop(idx);
        }
      }
    });
  }

  // --- Initialize App ---
  updateCanvasMetrics();
  setupWaveformInteractions();
  bindUIEvents();
  updateCentsReadouts();
  requestAnimationFrame(renderFrame);
})();
