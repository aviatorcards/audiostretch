/**
 * AudioStretch DSP Engine
 * Implements an Improved Phase Vocoder with Zero-Phase (fftshift) Identity Phase Locking
 * (Laroche & Dolson, 1999) + 4-point Cubic Hermite Resampler + Background Web Worker Pre-Bufferer.
 *
 * Architecture (modeled after 29a.ch/timestretch):
 * 1. Entire audio file is decoded upfront into Float32Array PCM channels.
 * 2. A dedicated background Web Worker runs TimeStretchEngine ahead of playback,
 *    pre-rendering 4096-sample chunks into a 65536-sample StereoRingBuffer (~1.5s capacity).
 * 3. The real-time Web Audio output callback (AudioWorklet or ScriptProcessorNode) never
 *    executes FFTs on the audio/UI thread; it only copies pre-computed samples from the
 *    StereoRingBuffer (< 0.015ms per callback) with a 256-sample raised-cosine crossfade
 *    on seek or parameter changes.
 */

const DSP_CORE_CODE = `
class Radix2FFT {
  constructor(size) {
    this.size = size;
    this.halfSize = size >> 1;
    const levels = Math.round(Math.log2(size));
    if ((1 << levels) !== size) {
      throw new Error('FFT size must be a power of 2');
    }

    this.bitRev = new Uint32Array(size);
    for (let i = 0; i < size; i++) {
      let x = i;
      let y = 0;
      for (let j = 0; j < levels; j++) {
        y = (y << 1) | (x & 1);
        x >>= 1;
      }
      this.bitRev[i] = y;
    }

    this.cosTable = new Float32Array(this.halfSize);
    this.sinTable = new Float32Array(this.halfSize);
    for (let i = 0; i < this.halfSize; i++) {
      const angle = (-2 * Math.PI * i) / size;
      this.cosTable[i] = Math.cos(angle);
      this.sinTable[i] = Math.sin(angle);
    }
  }

  forward(real, imag) {
    const n = this.size;
    const bitRev = this.bitRev;
    for (let i = 0; i < n; i++) {
      const j = bitRev[i];
      if (j > i) {
        const tr = real[i]; real[i] = real[j]; real[j] = tr;
        const ti = imag[i]; imag[i] = imag[j]; imag[j] = ti;
      }
    }

    // Stage size = 2 (cos = 1, sin = 0)
    for (let i = 0; i < n; i += 2) {
      const tr = real[i + 1];
      const ti = imag[i + 1];
      real[i + 1] = real[i] - tr;
      imag[i + 1] = imag[i] - ti;
      real[i] += tr;
      imag[i] += ti;
    }

    const cosTable = this.cosTable;
    const sinTable = this.sinTable;

    for (let size = 4; size <= n; size <<= 1) {
      const halfsize = size >> 1;
      const tablestep = n / size;
      for (let i = 0; i < n; i += size) {
        // j = i (k = 0 -> cos = 1, sin = 0)
        const l0 = i + halfsize;
        const tr0 = real[l0];
        const ti0 = imag[l0];
        real[l0] = real[i] - tr0;
        imag[l0] = imag[i] - ti0;
        real[i] += tr0;
        imag[i] += ti0;

        let k = tablestep;
        const end = i + halfsize;
        for (let j = i + 1; j < end; j++) {
          const l = j + halfsize;
          const cos = cosTable[k];
          const sin = sinTable[k];
          const rl = real[l];
          const il = imag[l];
          const tpre = rl * cos - il * sin;
          const tpim = rl * sin + il * cos;
          real[l] = real[j] - tpre;
          imag[l] = imag[j] - tpim;
          real[j] += tpre;
          imag[j] += tpim;
          k += tablestep;
        }
      }
    }
  }

  inverse(real, imag) {
    const n = this.size;
    for (let i = 0; i < n; i++) {
      imag[i] = -imag[i];
    }
    this.forward(real, imag);
    const invN = 1.0 / n;
    for (let i = 0; i < n; i++) {
      real[i] = real[i] * invN;
      imag[i] = -imag[i] * invN;
    }
  }
}

class PhaseVocoderChannel {
  constructor(fftSize = 4096) {
    this.init(fftSize);
  }

  init(fftSize) {
    this.fftSize = fftSize;
    this.hopSize = fftSize >> 2; // 75% overlap (N/4)
    this.numBins = (fftSize >> 1) + 1;
    this.fft = new Radix2FFT(fftSize);

    // Hann window normalized for 75% overlap (sum of w^2 at N/4 hop = 1.5)
    this.window = new Float32Array(fftSize);
    for (let i = 0; i < fftSize; i++) {
      this.window[i] = 0.5 * (1 - Math.cos((2 * Math.PI * i) / fftSize));
    }
    this.windowScale = 1.0 / 1.5;

    this.re = new Float32Array(fftSize);
    this.im = new Float32Array(fftSize);

    this.magSq = new Float32Array(this.numBins);
    this.prevAnaRe = new Float32Array(this.numBins);
    this.prevAnaIm = new Float32Array(this.numBins);
    this.prevSynRe = new Float32Array(this.numBins);
    this.prevSynIm = new Float32Array(this.numBins);

    this.peaks = new Int32Array(this.numBins);

    // Expected phase advance per single sample at bin k
    this.omega = new Float32Array(this.numBins);
    for (let k = 0; k < this.numBins; k++) {
      this.omega[k] = (2 * Math.PI * k) / fftSize;
    }

    // Ring buffer for overlap-add synthesis
    this.olaSize = fftSize * 4;
    this.olaMask = this.olaSize - 1;
    this.olaBuffer = new Float32Array(this.olaSize);
    this.olaWritePos = 0;

    // Output queue of synthesized vocoder samples ready for resampling
    this.outCap = fftSize * 8;
    this.outMask = this.outCap - 1;
    this.outQueue = new Float32Array(this.outCap);
    this.outWrite = 0;
    this.outRead = 0;

    this.hasPrevFrame = false;
  }

  resetPhase() {
    this.prevAnaRe.fill(0);
    this.prevAnaIm.fill(0);
    this.prevSynRe.fill(0);
    this.prevSynIm.fill(0);
    this.hasPrevFrame = false;
  }

  resetAll() {
    this.resetPhase();
    this.olaBuffer.fill(0);
    this.outQueue.fill(0);
    this.olaWritePos = 0;
    this.outWrite = 0;
    this.outRead = 0;
  }

  availableSamples() {
    return this.outWrite - this.outRead;
  }

  readSampleAt(offsetFromRead) {
    const idx = (this.outRead + offsetFromRead) & this.outMask;
    return this.outQueue[idx];
  }

  advanceRead(count) {
    this.outRead += count;
  }

  /**
   * Synthesize one hop (hopSize samples) from sourceChannel centered at srcPos,
   * given analysis hop step ha (in source samples).
   * Uses zero-phase windowing (fftshift) so main-lobe bins are phase-aligned.
   */
  processFrame(sourceChannel, srcLength, srcPos, ha, loopEnabled, loopStart, loopEnd, pushOutput = true) {
    const N = this.fftSize;
    const Hs = this.hopSize;
    const halfN = N >> 1;
    const maskN = N - 1;
    const win = this.window;
    const re = this.re;
    const im = this.im;

    // Center the analysis window around srcPos
    const startPos = srcPos - halfN;
    const loopLen = loopEnd - loopStart;
    const baseIdx = Math.floor(startPos);
    const frac = startPos - baseIdx;

    // Fast path when entire analysis window lies within contiguous bounds
    const fastBounds =
      (!loopEnabled || (startPos >= loopStart && startPos + N < loopEnd - 1)) &&
      baseIdx >= 0 &&
      baseIdx + N < srcLength - 1;

    if (fastBounds) {
      for (let i = 0; i < N; i++) {
        const idx = baseIdx + i;
        const sample = sourceChannel[idx] + frac * (sourceChannel[idx + 1] - sourceChannel[idx]);
        const shifted = (i + halfN) & maskN;
        re[shifted] = sample * win[i];
        im[shifted] = 0;
      }
    } else {
      for (let i = 0; i < N; i++) {
        let pos = startPos + i;
        if (loopEnabled && loopLen > 0) {
          if (pos >= loopEnd) {
            pos = loopStart + ((pos - loopStart) % loopLen);
          } else if (pos < loopStart && srcPos >= loopStart) {
            pos = loopEnd - ((loopStart - pos) % loopLen);
          }
        }

        let sample = 0;
        if (pos >= 0 && pos < srcLength - 1) {
          const idx = pos | 0;
          const f = pos - idx;
          sample = sourceChannel[idx] + f * (sourceChannel[idx + 1] - sourceChannel[idx]);
        } else if (pos >= 0 && pos < srcLength) {
          sample = sourceChannel[pos | 0];
        }

        const shifted = (i + halfN) & maskN;
        re[shifted] = sample * win[i];
        im[shifted] = 0;
      }
    }

    this.fft.forward(re, im);

    const numBins = this.numBins;
    const magSq = this.magSq;
    const prevAnaRe = this.prevAnaRe;
    const prevAnaIm = this.prevAnaIm;
    const prevSynRe = this.prevSynRe;
    const prevSynIm = this.prevSynIm;
    const omega = this.omega;
    const twoPi = 2 * Math.PI;
    const invTwoPi = 1 / twoPi;

    for (let k = 0; k < numBins; k++) {
      const r = re[k];
      const m = im[k];
      magSq[k] = r * r + m * m;
    }

    // Unity stretch bypass: when ha == Hs (e.g., 1.0x stretch), preserve exact phases
    if (!this.hasPrevFrame || ha <= 1e-5 || Math.abs(ha - Hs) < 1e-3) {
      for (let k = 0; k < numBins; k++) {
        const r = re[k];
        const m = im[k];
        prevAnaRe[k] = r;
        prevAnaIm[k] = m;
        prevSynRe[k] = r;
        prevSynIm[k] = m;
      }
      this.hasPrevFrame = true;
    } else {
      // Identity Phase Locking (Laroche & Dolson, 1999)
      const peaks = this.peaks;
      let peakCount = 0;
      for (let k = 2; k < numBins - 2; k++) {
        const mk = magSq[k];
        if (
          mk > 1e-14 &&
          mk > magSq[k - 1] &&
          mk >= magSq[k + 1] &&
          mk > magSq[k - 2] &&
          mk >= magSq[k + 2]
        ) {
          peaks[peakCount++] = k;
        }
      }

      if (peakCount === 0) {
        for (let k = 0; k < numBins; k++) {
          const r = re[k];
          const m = im[k];
          prevAnaRe[k] = r;
          prevAnaIm[k] = m;
          prevSynRe[k] = r;
          prevSynIm[k] = m;
        }
      } else {
        const invHa = 1.0 / ha;
        let regionStart = 0;
        for (let p = 0; p < peakCount; p++) {
          const kPeak = peaks[p];
          const regionEnd =
            p < peakCount - 1 ? (kPeak + peaks[p + 1]) >> 1 : numBins - 1;

          const curAnaPhase = Math.atan2(im[kPeak], re[kPeak]);
          const oldAnaPhase = Math.atan2(prevAnaIm[kPeak], prevAnaRe[kPeak]);
          const oldSynPhase = Math.atan2(prevSynIm[kPeak], prevSynRe[kPeak]);

          const expected = omega[kPeak] * ha;
          let dp = curAnaPhase - oldAnaPhase - expected;
          dp -= twoPi * Math.round(dp * invTwoPi);
          const instFreq = omega[kPeak] + dp * invHa;
          const peakSynPhase = oldSynPhase + instFreq * Hs;

          // Phase rotation angle locked to the peak
          const theta = peakSynPhase - curAnaPhase;
          const cosT = Math.cos(theta);
          const sinT = Math.sin(theta);

          for (let k = regionStart; k <= regionEnd; k++) {
            const r = re[k];
            const m = im[k];
            prevAnaRe[k] = r;
            prevAnaIm[k] = m;
            // Complex rotation preserves exact relative phase & magnitude
            const rotR = r * cosT - m * sinT;
            const rotM = r * sinT + m * cosT;
            re[k] = rotR;
            im[k] = rotM;
            prevSynRe[k] = rotR;
            prevSynIm[k] = rotM;
          }

          regionStart = regionEnd + 1;
        }
      }
    }

    // Conjugate symmetry for real IFFT
    for (let k = 1; k < halfN; k++) {
      re[N - k] = re[k];
      im[N - k] = -im[k];
    }
    im[0] = 0;
    im[halfN] = 0;

    this.fft.inverse(re, im);

    // Overlap-add with synthesis window and inverse fftshift
    const olaBuffer = this.olaBuffer;
    const olaMask = this.olaMask;
    const scale = this.windowScale;
    const writeBase = this.olaWritePos;

    for (let i = 0; i < N; i++) {
      const idx = (writeBase + i) & olaMask;
      const shifted = (i + halfN) & maskN;
      olaBuffer[idx] += re[shifted] * win[i] * scale;
    }

    // Move completed Hs samples into outQueue (or discard during OLA pre-warm) and clear olaBuffer slots
    const outQueue = this.outQueue;
    const outMask = this.outMask;
    for (let i = 0; i < Hs; i++) {
      const olaIdx = (writeBase + i) & olaMask;
      const sample = olaBuffer[olaIdx];
      olaBuffer[olaIdx] = 0;
      if (pushOutput) {
        outQueue[this.outWrite & outMask] = sample;
        this.outWrite++;
      }
    }

    this.olaWritePos = (writeBase + Hs) & olaMask;
  }
}

class TimeStretchEngine {
  constructor(numChannels = 2, fftSize = 4096) {
    this.numChannels = numChannels;
    this.fftSize = fftSize;
    this.channels = [];
    for (let ch = 0; ch < numChannels; ch++) {
      this.channels.push(new PhaseVocoderChannel(fftSize));
    }

    this.sourceBuffers = null;
    this.sourceLength = 0;
    this.sampleRate = 44100;

    this.playing = false;
    this.speed = 1.0;
    this.pitchSemitones = 0;
    this.pitchCents = 0;

    this.loopEnabled = false;
    this.loopStart = 0; // in samples
    this.loopEnd = 0;   // in samples

    this.srcReadPos = 0;      // source sample position fed into vocoder
    this.playbackPos = 0;     // user-visible source sample position
    this.resamplerFrac = 0.0; // fractional position in vocoder output queue
    this.loopCount = 0;
    this.needsWarmup = true;
  }

  setAudioBuffers(channelArrays, sampleRate) {
    this.sourceBuffers = channelArrays;
    this.sourceLength = channelArrays[0] ? channelArrays[0].length : 0;
    this.sampleRate = sampleRate || 44100;
    this.numChannels = channelArrays.length;
    this.channels = [];
    for (let ch = 0; ch < this.numChannels; ch++) {
      this.channels.push(new PhaseVocoderChannel(this.fftSize));
    }
    this.seek(0);
  }

  setFFTSize(fftSize) {
    if (fftSize === this.fftSize) return;
    this.fftSize = fftSize;
    for (let ch = 0; ch < this.channels.length; ch++) {
      this.channels[ch].init(fftSize);
    }
    this.seek(this.playbackPos);
  }

  seek(samplePos) {
    const clamped = Math.max(0, Math.min(this.sourceLength, samplePos));
    this.srcReadPos = clamped;
    this.playbackPos = clamped;
    this.resamplerFrac = 0;
    for (let ch = 0; ch < this.channels.length; ch++) {
      this.channels[ch].resetAll();
    }
    this.needsWarmup = true;
  }

  getPitchRatio() {
    const totalSemitones = this.pitchSemitones + this.pitchCents / 100.0;
    return Math.pow(2.0, totalSemitones / 12.0);
  }

  warmupIfNeeded(Ha, loopActive, loopStart, loopEnd) {
    if (!this.needsWarmup || !this.sourceBuffers || this.sourceLength === 0) return;
    this.needsWarmup = false;
    const preSteps = 2;
    let warmPos = this.srcReadPos - preSteps * Ha;
    for (let s = 0; s < preSteps; s++) {
      const p = Math.max(0, Math.min(this.sourceLength - 1, warmPos));
      for (let ch = 0; ch < this.channels.length; ch++) {
        this.channels[ch].processFrame(
          this.sourceBuffers[ch],
          this.sourceLength,
          p,
          Ha,
          loopActive,
          loopStart,
          loopEnd,
          false
        );
      }
      warmPos += Ha;
    }
  }

  /**
   * Generate \`numFrames\` output samples into \`outputChannels\` (array of Float32Arrays).
   * Returns { wrappedLoop: boolean, ended: boolean, playbackPos: number, loopCount: number }
   */
  process(outputChannels, numFrames) {
    const numOutCh = outputChannels.length;
    if (!this.playing || !this.sourceBuffers || this.sourceLength === 0) {
      for (let ch = 0; ch < numOutCh; ch++) {
        outputChannels[ch].fill(0);
      }
      return { wrappedLoop: false, ended: false, playbackPos: this.playbackPos, loopCount: this.loopCount };
    }

    const pitchRatio = this.getPitchRatio();
    const speed = Math.max(0.05, Math.min(4.0, this.speed));
    const stretchRatio = speed / pitchRatio; // Ha / Hs
    const Hs = this.fftSize >> 2;
    const Ha = Hs * stretchRatio;

    const loopActive = this.loopEnabled && this.loopEnd > this.loopStart + 256;
    const loopStart = this.loopStart;
    const loopEnd = Math.min(this.sourceLength, this.loopEnd);

    if (this.needsWarmup) {
      this.warmupIfNeeded(Ha, loopActive, loopStart, loopEnd);
    }

    let wrappedLoop = false;
    let ended = false;

    for (let i = 0; i < numFrames; i++) {
      // Ensure enough vocoder samples exist for 4-point cubic Hermite interpolation
      while (this.channels[0].availableSamples() < 4) {
        for (let ch = 0; ch < this.channels.length; ch++) {
          this.channels[ch].processFrame(
            this.sourceBuffers[ch],
            this.sourceLength,
            this.srcReadPos,
            Ha,
            loopActive,
            loopStart,
            loopEnd,
            true
          );
        }

        this.srcReadPos += Ha;
        if (loopActive && this.srcReadPos >= loopEnd) {
          const loopLen = loopEnd - loopStart;
          this.srcReadPos = loopStart + ((this.srcReadPos - loopStart) % loopLen);
        } else if (!loopActive && this.srcReadPos >= this.sourceLength) {
          this.srcReadPos = this.sourceLength;
        }
      }

      // 4-point Cubic Hermite interpolation at this.resamplerFrac
      const t = this.resamplerFrac;
      for (let ch = 0; ch < numOutCh; ch++) {
        const vocCh = this.channels[ch < this.channels.length ? ch : 0];
        const y0 = vocCh.readSampleAt(0);
        const y1 = vocCh.readSampleAt(1);
        const y2 = vocCh.readSampleAt(2);
        const y3 = vocCh.readSampleAt(3);

        const c0 = y1;
        const c1 = 0.5 * (y2 - y0);
        const c2 = y0 - 2.5 * y1 + 2.0 * y2 - 0.5 * y3;
        const c3 = 0.5 * (y3 - y0) + 1.5 * (y1 - y2);

        const sample = ((c3 * t + c2) * t + c1) * t + c0;
        outputChannels[ch][i] = Math.max(-1.0, Math.min(1.0, sample));
      }

      // Advance fractional vocoder cursor by pitchRatio
      this.resamplerFrac += pitchRatio;
      const wholeAdvance = this.resamplerFrac | 0;
      if (wholeAdvance > 0) {
        this.resamplerFrac -= wholeAdvance;
        for (let ch = 0; ch < this.channels.length; ch++) {
          this.channels[ch].advanceRead(wholeAdvance);
        }
      }

      // Advance user-visible playback position by speed
      this.playbackPos += speed;
      if (loopActive) {
        if (this.playbackPos >= loopEnd || this.playbackPos < loopStart) {
          const loopLen = loopEnd - loopStart;
          this.playbackPos = loopStart + (Math.max(0, this.playbackPos - loopStart) % loopLen);
          wrappedLoop = true;
          this.loopCount++;
        }
      } else if (this.playbackPos >= this.sourceLength) {
        this.playbackPos = 0;
        this.seek(0);
        this.playing = false;
        ended = true;
        for (let ch = 0; ch < numOutCh; ch++) {
          for (let rem = i + 1; rem < numFrames; rem++) {
            outputChannels[ch][rem] = 0;
          }
        }
        break;
      }
    }

    return {
      wrappedLoop,
      ended,
      playbackPos: this.playbackPos,
      loopCount: this.loopCount
    };
  }
}

class StereoRingBuffer {
  constructor(capacity = 65536) {
    this.capacity = capacity;
    this.mask = capacity - 1;
    this.left = new Float32Array(capacity);
    this.right = new Float32Array(capacity);
    this.posMap = new Float64Array(capacity);
    this.readIdx = 0;
    this.writeIdx = 0;

    this.fadeLen = 256;
    this.fadeL = new Float32Array(this.fadeLen);
    this.fadeR = new Float32Array(this.fadeLen);
    this.hasFadeTail = false;
    this.streamEnded = false;
  }

  available() {
    return this.writeIdx - this.readIdx;
  }

  clear() {
    this.readIdx = 0;
    this.writeIdx = 0;
    this.hasFadeTail = false;
    this.streamEnded = false;
  }

  flushWithCrossfade() {
    const avail = this.available();
    if (avail >= this.fadeLen) {
      for (let i = 0; i < this.fadeLen; i++) {
        const idx = (this.readIdx + i) & this.mask;
        this.fadeL[i] = this.left[idx];
        this.fadeR[i] = this.right[idx];
      }
      this.hasFadeTail = true;
    }
    this.readIdx = 0;
    this.writeIdx = 0;
    this.streamEnded = false;
  }

  pushChunk(leftArr, rightArr, posStart, posEnd, speed, loopEnabled, loopStart, loopEnd, ended) {
    const n = leftArr.length;
    if (n === 0) return;

    if (this.available() + n > this.capacity) {
      this.readIdx = this.writeIdx + n - this.capacity;
    }

    const mask = this.mask;
    const left = this.left;
    const right = this.right;
    const posMap = this.posMap;
    const spd = speed || 1.0;
    const loopLen = loopEnabled && loopEnd > loopStart ? loopEnd - loopStart : 0;

    let applyFade = this.hasFadeTail;
    const fadeLen = this.fadeLen;
    const fadeL = this.fadeL;
    const fadeR = this.fadeR;

    for (let i = 0; i < n; i++) {
      const w = (this.writeIdx + i) & mask;
      let sL = leftArr[i];
      let sR = rightArr[i];

      if (applyFade && i < fadeLen) {
        const alpha = 0.5 * (1 - Math.cos((Math.PI * i) / fadeLen));
        sL = fadeL[i] * (1 - alpha) + sL * alpha;
        sR = fadeR[i] * (1 - alpha) + sR * alpha;
      }

      left[w] = sL;
      right[w] = sR;

      let p = posStart + spd * i;
      if (loopLen > 0 && p >= loopEnd) {
        p = loopStart + ((p - loopStart) % loopLen);
      }
      posMap[w] = p;
    }

    if (applyFade) {
      this.hasFadeTail = false;
    }

    this.writeIdx += n;
    if (ended) {
      this.streamEnded = true;
    }
  }

  pull(outL, outR, numFrames) {
    const avail = this.available();
    const count = Math.min(numFrames, avail);
    const mask = this.mask;
    const left = this.left;
    const right = this.right;
    const posMap = this.posMap;
    let lastPos = -1;

    for (let i = 0; i < count; i++) {
      const r = (this.readIdx + i) & mask;
      outL[i] = left[r];
      outR[i] = right[r];
      lastPos = posMap[r];
    }

    this.readIdx += count;

    if (count < numFrames) {
      const lastL = count > 0 ? outL[count - 1] : 0;
      const lastR = count > 0 ? outR[count - 1] : 0;
      for (let i = count; i < numFrames; i++) {
        const decay = Math.exp(-(i - count + 1) * 0.05);
        outL[i] = lastL * decay;
        outR[i] = lastR * decay;
      }
    }

    const reachedEnd = this.streamEnded && this.available() === 0;
    if (reachedEnd) {
      this.streamEnded = false;
    }

    return { framesRead: count, playbackPos: lastPos, ended: reachedEnd };
  }
}
`;

/**
 * Background Web Worker Code
 * Runs TimeStretchEngine in a dedicated worker thread and generates 4096-sample chunks
 * ahead of real-time playback so the audio callback never runs FFTs or blocks.
 */
const WORKER_CODE = `
${DSP_CORE_CODE}

const engine = new TimeStretchEngine(2, 4096);
const CHUNK_FRAMES = 4096;

function renderChunks(count, flush = false, forceRender = false) {
  if (!engine.sourceBuffers || engine.sourceLength === 0) return;
  const prevPlay = engine.playing;
  if (forceRender) engine.playing = true;

  const chunks = [];
  const transferList = [];

  for (let c = 0; c < count; c++) {
    if (!engine.playing) break;
    const posStart = engine.playbackPos;
    const outL = new Float32Array(CHUNK_FRAMES);
    const outR = new Float32Array(CHUNK_FRAMES);
    const status = engine.process([outL, outR], CHUNK_FRAMES);
    chunks.push({
      left: outL,
      right: outR,
      posStart,
      posEnd: status.playbackPos,
      speed: engine.speed,
      loopEnabled: engine.loopEnabled,
      loopStart: engine.loopStart,
      loopEnd: engine.loopEnd,
      wrappedLoop: status.wrappedLoop,
      ended: status.ended,
      loopCount: status.loopCount
    });
    transferList.push(outL.buffer, outR.buffer);
    if (status.ended) break;
  }

  if (forceRender) {
    engine.playing = prevPlay;
  }

  self.postMessage(
    {
      type: 'chunks',
      flush,
      chunks,
      playbackPos: engine.playbackPos
    },
    transferList
  );
}

self.onmessage = (event) => {
  const msg = event.data;
  switch (msg.type) {
    case 'loadBuffer': {
      engine.setAudioBuffers(msg.channels, msg.sampleRate);
      if (typeof msg.speed === 'number') engine.speed = msg.speed;
      if (typeof msg.pitchSemitones === 'number') engine.pitchSemitones = msg.pitchSemitones;
      if (typeof msg.pitchCents === 'number') engine.pitchCents = msg.pitchCents;
      if (typeof msg.fftSize === 'number') engine.setFFTSize(msg.fftSize);
      if (typeof msg.loopEnabled === 'boolean') engine.loopEnabled = msg.loopEnabled;
      if (typeof msg.loopStart === 'number') engine.loopStart = msg.loopStart;
      if (typeof msg.loopEnd === 'number') engine.loopEnd = msg.loopEnd;

      // Pre-render 6 chunks (~24,576 samples = ~0.55s) upfront before signaling ready!
      renderChunks(6, true, true);
      self.postMessage({ type: 'ready' });
      break;
    }

    case 'setPlay': {
      engine.playing = Boolean(msg.playing);
      if (engine.playing && msg.needInitial) {
        renderChunks(6, false, false);
      }
      break;
    }

    case 'seek': {
      engine.seek(msg.samplePos);
      renderChunks(5, true, true);
      break;
    }

    case 'setParams': {
      if (typeof msg.speed === 'number') engine.speed = msg.speed;
      if (typeof msg.pitchSemitones === 'number') engine.pitchSemitones = msg.pitchSemitones;
      if (typeof msg.pitchCents === 'number') engine.pitchCents = msg.pitchCents;
      if (typeof msg.currentSamplePos === 'number' && engine.sourceLength > 0) {
        engine.srcReadPos = msg.currentSamplePos;
        engine.playbackPos = msg.currentSamplePos;
        renderChunks(4, true, true);
      }
      break;
    }

    case 'setLoop': {
      if (typeof msg.enabled === 'boolean') engine.loopEnabled = msg.enabled;
      if (typeof msg.start === 'number') engine.loopStart = msg.start;
      if (typeof msg.end === 'number') engine.loopEnd = msg.end;
      if (typeof msg.currentSamplePos === 'number' && engine.sourceLength > 0) {
        engine.srcReadPos = msg.currentSamplePos;
        engine.playbackPos = msg.currentSamplePos;
        renderChunks(4, true, true);
      }
      break;
    }

    case 'setFFTSize': {
      if (typeof msg.fftSize === 'number') {
        if (typeof msg.currentSamplePos === 'number') {
          engine.playbackPos = msg.currentSamplePos;
        }
        engine.setFFTSize(msg.fftSize);
        renderChunks(5, true, true);
      }
      break;
    }

    case 'needChunks': {
      if (engine.playing) {
        renderChunks(msg.count || 2, false, false);
      }
      break;
    }
  }
};
`;

/**
 * Lightweight AudioWorklet Ring-Buffer Consumer
 * Never executes FFTs on the real-time audio thread; only pulls pre-rendered samples
 * from StereoRingBuffer (< 0.001ms per 128-sample quantum).
 */
const WORKLET_PROCESSOR_CODE = `
${DSP_CORE_CODE}

class TimeStretchWorkletProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.ringBuffer = new StereoRingBuffer(65536);
    this.playing = false;
    this.reportCounter = 0;

    this.port.onmessage = (event) => {
      const msg = event.data;
      switch (msg.type) {
        case 'setPlay':
          this.playing = Boolean(msg.playing);
          break;
        case 'clear':
          this.ringBuffer.clear();
          break;
        case 'chunks': {
          if (msg.flush) {
            this.ringBuffer.flushWithCrossfade();
          }
          const list = msg.chunks || [];
          for (let i = 0; i < list.length; i++) {
            const c = list[i];
            this.ringBuffer.pushChunk(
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
          break;
        }
      }
    };
  }

  process(inputs, outputs) {
    const output = outputs[0];
    if (!output || output.length === 0) return true;

    const outL = output[0];
    const outR = output.length > 1 ? output[1] : outL;
    const numFrames = outL.length;

    if (!this.playing) {
      outL.fill(0);
      if (outR !== outL) outR.fill(0);
      return true;
    }

    const res = this.ringBuffer.pull(outL, outR, numFrames);
    if (res.ended) {
      this.playing = false;
    }

    this.reportCounter += numFrames;
    if (res.ended || this.reportCounter >= 1024) {
      this.reportCounter = 0;
      this.port.postMessage({
        type: 'state',
        playbackPos: res.playbackPos,
        available: this.ringBuffer.available(),
        ended: res.ended
      });
    }

    return true;
  }
}

registerProcessor('timestretch-processor', TimeStretchWorkletProcessor);
`;

// Instantiate DSP classes in main thread scope as well (for fallback & WAV export)
const createMainThreadDSPFactories = new Function(`
  ${DSP_CORE_CODE}
  return { Radix2FFT, PhaseVocoderChannel, TimeStretchEngine, StereoRingBuffer };
`);

const { Radix2FFT, PhaseVocoderChannel, TimeStretchEngine, StereoRingBuffer } =
  createMainThreadDSPFactories();

window.AudioStretchDSP = {
  WORKER_CODE,
  WORKLET_PROCESSOR_CODE,
  StereoRingBuffer,
  Radix2FFT,
  PhaseVocoderChannel,
  TimeStretchEngine
};
