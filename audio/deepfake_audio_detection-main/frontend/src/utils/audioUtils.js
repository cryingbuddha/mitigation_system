/**
 * Audio Utilities for Deepfake Detection Frontend
 * ================================================
 * 
 * Handles audio capture, processing, and WebSocket communication.
 */

/**
 * Audio configuration constants
 */
export const AUDIO_CONFIG = {
  SAMPLE_RATE: 16000,
  CHANNELS: 1,
  CHUNK_SIZE: 4096,
  FORMAT: 'float32',
};

/**
 * Convert Float32Array to PCM16 bytes
 * @param {Float32Array} float32Array 
 * @returns {ArrayBuffer}
 */
export function float32ToInt16(float32Array) {
  const int16Array = new Int16Array(float32Array.length);
  for (let i = 0; i < float32Array.length; i++) {
    const s = Math.max(-1, Math.min(1, float32Array[i]));
    int16Array[i] = s < 0 ? s * 0x8000 : s * 0x7FFF;
  }
  return int16Array.buffer;
}

/**
 * Convert Float32Array to bytes for WebSocket transmission
 * @param {Float32Array} float32Array 
 * @returns {ArrayBuffer}
 */
export function float32ToBytes(float32Array) {
  return float32Array.buffer.slice(0);
}

/**
 * Downsample audio from one sample rate to another
 * @param {Float32Array} audioData 
 * @param {number} fromSampleRate 
 * @param {number} toSampleRate 
 * @returns {Float32Array}
 */
export function downsample(audioData, fromSampleRate, toSampleRate) {
  if (fromSampleRate === toSampleRate) {
    return audioData;
  }
  
  const ratio = fromSampleRate / toSampleRate;
  const newLength = Math.round(audioData.length / ratio);
  const result = new Float32Array(newLength);
  
  for (let i = 0; i < newLength; i++) {
    const start = Math.floor(i * ratio);
    const end = Math.floor((i + 1) * ratio);
    let sum = 0;
    for (let j = start; j < end && j < audioData.length; j++) {
      sum += audioData[j];
    }
    result[i] = sum / (end - start);
  }
  
  return result;
}

/**
 * Calculate RMS (Root Mean Square) of audio data
 * @param {Float32Array} audioData 
 * @returns {number}
 */
export function calculateRMS(audioData) {
  let sum = 0;
  for (let i = 0; i < audioData.length; i++) {
    sum += audioData[i] * audioData[i];
  }
  return Math.sqrt(sum / audioData.length);
}

/**
 * Calculate audio level in decibels
 * @param {Float32Array} audioData 
 * @returns {number}
 */
export function calculateLevel(audioData) {
  const rms = calculateRMS(audioData);
  const db = 20 * Math.log10(Math.max(rms, 0.0001));
  // Normalize to 0-100 range (assuming -60dB to 0dB range)
  return Math.max(0, Math.min(100, (db + 60) / 60 * 100));
}

/**
 * Audio Recorder class for capturing microphone input
 */
export class AudioRecorder {
  constructor(options = {}) {
    this.sampleRate = options.sampleRate || AUDIO_CONFIG.SAMPLE_RATE;
    this.onAudioData = options.onAudioData || (() => {});
    this.onLevel = options.onLevel || (() => {});
    this.onError = options.onError || console.error;
    
    this.audioContext = null;
    this.mediaStream = null;
    this.workletNode = null;
    this.sourceNode = null;
    this.isRecording = false;
  }
  
  async start() {
    try {
      // Request microphone access
      this.mediaStream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          sampleRate: this.sampleRate,
          echoCancellation: true,
          noiseSuppression: true,
        }
      });
      
      // Create audio context
      this.audioContext = new AudioContext({
        sampleRate: this.sampleRate,
      });
      
      // Create source from microphone
      this.sourceNode = this.audioContext.createMediaStreamSource(this.mediaStream);
      
      // Create script processor for audio data
      // Note: ScriptProcessorNode is deprecated but has better compatibility
      // In production, use AudioWorkletNode
      const bufferSize = 4096;
      this.processorNode = this.audioContext.createScriptProcessor(bufferSize, 1, 1);
      
      this.processorNode.onaudioprocess = (event) => {
        if (!this.isRecording) return;
        
        const inputData = event.inputBuffer.getChannelData(0);
        
        // Calculate and report level
        const level = calculateLevel(inputData);
        this.onLevel(level);
        
        // Downsample if needed
        const actualSampleRate = this.audioContext.sampleRate;
        let audioData = inputData;
        
        if (actualSampleRate !== this.sampleRate) {
          audioData = downsample(inputData, actualSampleRate, this.sampleRate);
        }
        
        // Send audio data
        this.onAudioData(new Float32Array(audioData));
      };
      
      // Connect nodes
      this.sourceNode.connect(this.processorNode);
      this.processorNode.connect(this.audioContext.destination);
      
      this.isRecording = true;
      return true;
      
    } catch (error) {
      this.onError(error);
      return false;
    }
  }
  
  stop() {
    this.isRecording = false;
    
    if (this.processorNode) {
      this.processorNode.disconnect();
      this.processorNode = null;
    }
    
    if (this.sourceNode) {
      this.sourceNode.disconnect();
      this.sourceNode = null;
    }
    
    if (this.mediaStream) {
      this.mediaStream.getTracks().forEach(track => track.stop());
      this.mediaStream = null;
    }
    
    if (this.audioContext) {
      this.audioContext.close();
      this.audioContext = null;
    }
  }
  
  get recording() {
    return this.isRecording;
  }
}

/**
 * WebSocket client for streaming audio
 */
export class StreamingClient {
  constructor(options = {}) {
    this.url = options.url || 'ws://localhost:8000/ws/stream';
    this.onPrediction = options.onPrediction || (() => {});
    this.onConnect = options.onConnect || (() => {});
    this.onDisconnect = options.onDisconnect || (() => {});
    this.onError = options.onError || console.error;
    
    this.ws = null;
    this.isConnected = false;
    this.reconnectAttempts = 0;
    this.maxReconnectAttempts = 5;
  }
  
  connect() {
    return new Promise((resolve, reject) => {
      try {
        this.ws = new WebSocket(this.url);
        this.ws.binaryType = 'arraybuffer';
        
        this.ws.onopen = () => {
          this.isConnected = true;
          this.reconnectAttempts = 0;
          this.onConnect();
          resolve(true);
        };
        
        this.ws.onmessage = (event) => {
          try {
            const data = JSON.parse(event.data);
            this.onPrediction(data);
          } catch (error) {
            console.error('Failed to parse message:', error);
          }
        };
        
        this.ws.onerror = (error) => {
          this.onError(error);
          reject(error);
        };
        
        this.ws.onclose = () => {
          this.isConnected = false;
          this.onDisconnect();
        };
        
      } catch (error) {
        reject(error);
      }
    });
  }
  
  disconnect() {
    if (this.ws) {
      this.ws.close();
      this.ws = null;
    }
    this.isConnected = false;
  }
  
  sendAudio(audioData) {
    if (this.ws && this.isConnected && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(float32ToBytes(audioData));
    }
  }
  
  sendControl(message) {
    if (this.ws && this.isConnected && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify(message));
    }
  }
  
  reset() {
    this.sendControl({ type: 'reset' });
  }
  
  get connected() {
    return this.isConnected && this.ws?.readyState === WebSocket.OPEN;
  }
}

/**
 * File upload and analysis
 */
export async function analyzeFile(file) {
  const formData = new FormData();
  formData.append('file', file);
  
  const response = await fetch('/api/detect', {
    method: 'POST',
    body: formData,
  });
  
  if (!response.ok) {
    const error = await response.json();
    throw new Error(error.detail || 'Analysis failed');
  }
  
  return response.json();
}

/**
 * Check API health
 */
export async function checkHealth() {
  try {
    const response = await fetch('/api/health');
    return response.ok;
  } catch {
    return false;
  }
}
