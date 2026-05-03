// Content script for real-time deepfake detection
(function() {
    'use strict';

    console.log('🔍 Deepfake Detector content script loaded successfully!');

    let autoDetectEnabled = false;
    let serverUrl = 'http://localhost:8000';

    // Load settings from storage
    try {
        chrome.storage.local.get(['autoDetect', 'serverUrl'], (data) => {
            autoDetectEnabled = data.autoDetect || false;
            serverUrl = data.serverUrl || 'http://localhost:8000';
            console.log('Extension settings loaded:', { autoDetectEnabled, serverUrl });

            // Add a small indicator that extension is loaded
            const indicator = document.createElement('div');
            indicator.textContent = '🔍 Deepfake Detector Active';
            indicator.style.cssText = `
                position: fixed;
                top: 10px;
                left: 10px;
                background: rgba(0, 123, 255, 0.8);
                color: white;
                padding: 5px 10px;
                border-radius: 5px;
                font-size: 12px;
                z-index: 9999;
                pointer-events: none;
            `;
            document.body.appendChild(indicator);

            // Remove indicator after 3 seconds
            setTimeout(() => {
                if (indicator.parentNode) {
                    indicator.remove();
                }
            }, 3000);

            if (autoDetectEnabled) {
                console.log('Auto-detection enabled, initializing...');
                initAudioDetection();
            } else {
                console.log('Auto-detection disabled');
            }
        });
    } catch (e) {
        console.error('Failed to load extension settings:', e);
    }

    // Listen for settings changes
    try {
        chrome.storage.onChanged.addListener((changes) => {
            if (changes.autoDetect) {
                autoDetectEnabled = changes.autoDetect.newValue;
                if (autoDetectEnabled) {
                    initAudioDetection();
                } else {
                    removeOverlays();
                }
            }
            if (changes.serverUrl) {
                serverUrl = changes.serverUrl.newValue;
            }
        });
    } catch (e) {
        console.error('Failed to set up storage listener:', e);
    }

    function initAudioDetection() {
        try {
            console.log('Initializing audio detection...');

            // Find all existing audio elements
            const audios = document.querySelectorAll('audio');
            console.log('Found', audios.length, 'audio elements on page');

            audios.forEach((audio, index) => {
                console.log('Audio', index + 1, ':', {
                    duration: audio.duration,
                    src: audio.src || audio.currentSrc
                });

                if (!audio.hasAttribute('data-deepfake-checked')) {
                    setupAudioDetection(audio);
                }
            });

            // Simple polling for new audios
            setInterval(() => {
                if (!autoDetectEnabled) return;
                const newAudios = document.querySelectorAll('audio:not([data-deepfake-checked])');
                if (newAudios.length > 0) {
                    console.log('Found', newAudios.length, 'new audio elements');
                    newAudios.forEach(setupAudioDetection);
                }
            }, 2000);
        } catch (e) {
            console.error('Failed to initialize audio detection:', e);
        }
    }

    function setupAudioDetection(audio) {
        try {
            if (audio.hasAttribute('data-deepfake-checked')) return;
            audio.setAttribute('data-deepfake-checked', 'true');

            console.log('Setting up detection for audio element');

            // Create overlay with analyze button
            const overlay = document.createElement('div');
            overlay.className = 'deepfake-overlay';
            overlay.innerHTML = `
                <div class="deepfake-status">
                    <span class="deepfake-icon">🎵</span>
                    <span class="deepfake-text">Audio detected</span>
                    <button class="analyze-live-btn" title="Analyze this audio in real-time">🔍</button>
                </div>
            `;
            overlay.style.cssText = `
                position: absolute;
                top: 10px;
                right: 10px;
                background: rgba(0,0,0,0.8);
                color: white;
                padding: 5px 10px;
                border-radius: 5px;
                font-size: 12px;
                z-index: 10000;
                display: flex;
                align-items: center;
                gap: 5px;
            `;

            // Style the analyze button
            const analyzeBtn = overlay.querySelector('.analyze-live-btn');
            analyzeBtn.style.cssText = `
                background: rgba(34, 197, 94, 0.8);
                border: none;
                border-radius: 3px;
                color: white;
                cursor: pointer;
                padding: 2px 6px;
                font-size: 10px;
                transition: background 0.2s;
            `;
            analyzeBtn.addEventListener('mouseenter', () => {
                analyzeBtn.style.background = 'rgba(34, 197, 94, 1)';
            });
            analyzeBtn.addEventListener('mouseleave', () => {
                analyzeBtn.style.background = 'rgba(34, 197, 94, 0.8)';
            });

            // Make sure parent has relative positioning
            const parent = audio.parentElement || audio;
            if (getComputedStyle(parent).position === 'static') {
                parent.style.position = 'relative';
            }
            parent.appendChild(overlay);

            console.log('Overlay added to audio');

            // Add click handler for real-time analysis
            analyzeBtn.addEventListener('click', (e) => {
                e.stopPropagation();
                startRealTimeAnalysis(audio, overlay);
            });

        } catch (e) {
            console.error('Failed to setup audio detection:', e);
        }
    }

    function displayResult(overlay, probability) {
        const percentage = Math.round(probability * 100);
        const icon = overlay.querySelector('.deepfake-icon');
        const text = overlay.querySelector('.deepfake-text');

        if (percentage < 30) {
            icon.textContent = '✅';
            text.textContent = `Real Audio (${percentage}% fake)`;
            overlay.style.background = 'rgba(34, 197, 94, 0.8)';
        } else if (percentage < 70) {
            icon.textContent = '⚠️';
            text.textContent = `Suspicious Audio (${percentage}% fake)`;
            overlay.style.background = 'rgba(251, 191, 36, 0.8)';
        } else {
            icon.textContent = '❌';
            text.textContent = `Deepfake Audio (${percentage}% fake)`;
            overlay.style.background = 'rgba(239, 68, 68, 0.8)';
        }
    }

    async function startRealTimeAnalysis(audio, overlay) {
        try {
            console.log('Starting real-time analysis for audio element');

            overlay.querySelector('.deepfake-text').textContent = 'Analyzing...';
            overlay.querySelector('.deepfake-icon').textContent = '⏳';
            overlay.style.background = 'rgba(251, 191, 36, 0.8)';

            const analyzeBtn = overlay.querySelector('.analyze-live-btn');
            if (analyzeBtn) analyzeBtn.style.display = 'none';

            if (typeof audio.captureStream === 'function') {
                await analyzeCapturedAudio(audio, overlay);
                return;
            }

            const audioSrc = audio.src || audio.currentSrc;
            if (!audioSrc) {
                throw new Error('No audio source available');
            }

            console.log('Audio source:', audioSrc);

            if (isDownloadableAudio(audioSrc)) {
                await analyzeDownloadableAudio(audioSrc, overlay);
            } else {
                overlay.querySelector('.deepfake-text').textContent = 'Live stream not supported here';
                overlay.querySelector('.deepfake-icon').textContent = '⚠️';
                overlay.style.background = 'rgba(251, 191, 36, 0.8)';
                if (analyzeBtn) analyzeBtn.style.display = 'inline-block';
            }

        } catch (error) {
            console.error('Real-time analysis failed:', error);
            overlay.querySelector('.deepfake-text').textContent = 'Analysis failed';
            overlay.querySelector('.deepfake-icon').textContent = '❌';
            overlay.style.background = 'rgba(239, 68, 68, 0.8)';

            const analyzeBtn = overlay.querySelector('.analyze-live-btn');
            if (analyzeBtn) analyzeBtn.style.display = 'inline-block';
        }
    }

    async function analyzeCapturedAudio(audio, overlay) {
        const wsUrl = serverUrl.replace(/^http(s?):/, 'ws$1:').replace(/\/$/, '') + '/ws/stream';
        const audioContext = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: 16000 });
        const stream = audio.captureStream();
        const source = audioContext.createMediaStreamSource(stream);
        const processor = audioContext.createScriptProcessor(4096, 1, 1);

        let ws;
        let lastResult = null;
        let analysisActive = true;

        return new Promise((resolve, reject) => {
            const cleanup = () => {
                analysisActive = false;
                try {
                    processor.disconnect();
                } catch (e) {
                    console.warn('Processor disconnect failed', e);
                }
                try {
                    source.disconnect();
                } catch (e) {
                    console.warn('Source disconnect failed', e);
                }
                if (ws && ws.readyState === WebSocket.OPEN) {
                    ws.close();
                }
                const analyzeBtn = overlay.querySelector('.analyze-live-btn');
                if (analyzeBtn) analyzeBtn.style.display = 'inline-block';
            };

            ws = new WebSocket(wsUrl);

            ws.onopen = () => {
                console.log('WebSocket connected for real-time captured audio');
                source.connect(processor);
                processor.connect(audioContext.destination);
            };

            ws.onmessage = (event) => {
                try {
                    const data = JSON.parse(event.data);
                    console.log('Received prediction:', data);
                    if (data.type === 'prediction') {
                        lastResult = data;
                        displayResult(overlay, data.probability);
                        overlay.querySelector('.deepfake-text').textContent = `Live (${data.latency_ms}ms)`;
                    }
                } catch (e) {
                    console.error('Failed to parse WebSocket message:', e);
                }
            };

            ws.onerror = (error) => {
                console.error('WebSocket error:', error);
                cleanup();
                reject(error);
            };

            ws.onclose = () => {
                console.log('WebSocket closed');
                cleanup();
                if (lastResult) {
                    displayResult(overlay, lastResult.probability);
                }
                resolve();
            };

            processor.onaudioprocess = (event) => {
                if (!analysisActive || !ws || ws.readyState !== WebSocket.OPEN) return;
                const input = event.inputBuffer.getChannelData(0);
                if (input.length === 0) return;
                ws.send(input.buffer);
            };

            audio.addEventListener('ended', () => {
                console.log('Audio element ended, closing websocket');
                if (ws && ws.readyState === WebSocket.OPEN) {
                    ws.close();
                }
            });

            setTimeout(() => {
                if (analysisActive && ws && ws.readyState === WebSocket.OPEN) {
                    ws.close();
                }
            }, 60000);
        });
    }

    function isDownloadableAudio(url) {
        // Check if URL looks like a downloadable audio file
        const audioExtensions = ['.mp3', '.wav', '.flac', '.ogg', '.m4a', '.aac'];
        const lowerUrl = url.toLowerCase();
        return audioExtensions.some(ext => lowerUrl.includes(ext)) ||
               url.startsWith('blob:') === false; // blob URLs are usually not downloadable
    }

    async function analyzeDownloadableAudio(audioUrl, overlay) {
        try {
            console.log('Fetching audio from:', audioUrl);

            // Fetch the audio file
            const response = await fetch(audioUrl);
            if (!response.ok) {
                throw new Error(`Failed to fetch audio: ${response.status}`);
            }

            const arrayBuffer = await response.arrayBuffer();
            console.log('Audio fetched, size:', arrayBuffer.byteLength);

            // Use Web Audio API to decode and convert to proper format
            const audioContext = new (window.AudioContext || window.webkitAudioContext)();
            const audioBuffer = await audioContext.decodeAudioData(arrayBuffer);

            console.log('Audio decoded:', {
                duration: audioBuffer.duration,
                sampleRate: audioBuffer.sampleRate,
                numberOfChannels: audioBuffer.numberOfChannels
            });

            // Convert to mono and target sample rate (16kHz)
            const targetSampleRate = 16000;
            const monoBuffer = convertToMono(audioBuffer);
            const resampledBuffer = resampleAudio(monoBuffer, audioBuffer.sampleRate, targetSampleRate);

            console.log('Audio processed for streaming');

            // Establish WebSocket connection
            const wsUrl = serverUrl.replace(/^http(s?):/, 'ws$1:').replace(/\/$/, '') + '/ws/stream';
            const ws = new WebSocket(wsUrl);

            return new Promise((resolve, reject) => {
                let analysisComplete = false;
                let lastResult = null;

                ws.onopen = () => {
                    console.log('WebSocket connected for real-time analysis');

                    // Send audio data in chunks (1 second chunks)
                    const samplesPerSecond = targetSampleRate;
                    const chunkSize = samplesPerSecond; // 1 second
                    let offset = 0;

                    const sendChunk = () => {
                        if (offset >= resampledBuffer.length || analysisComplete) {
                            ws.close();
                            return;
                        }

                        const end = Math.min(offset + chunkSize, resampledBuffer.length);
                        const chunk = resampledBuffer.slice(offset, end);

                        // Convert to float32 bytes
                        const float32Array = new Float32Array(chunk);
                        const buffer = float32Array.buffer.slice(0); // Copy buffer
                        ws.send(buffer);

                        offset = end;

                        // Send next chunk after a short delay to simulate real-time
                        setTimeout(sendChunk, 1000); // 1 second delay
                    };

                    // Start sending chunks
                    sendChunk();
                };

                ws.onmessage = (event) => {
                    try {
                        const data = JSON.parse(event.data);
                        console.log('Received prediction:', data);

                        if (data.type === 'prediction') {
                            lastResult = data;
                            // Update overlay with real-time result
                            displayResult(overlay, data.probability);

                            // Add latency info
                            const latency = data.latency_ms;
                            overlay.querySelector('.deepfake-text').textContent +=
                                ` (${latency}ms)`;
                        }
                    } catch (e) {
                        console.error('Failed to parse WebSocket message:', e);
                    }
                };

                ws.onerror = (error) => {
                    console.error('WebSocket error:', error);
                    reject(error);
                };

                ws.onclose = () => {
                    console.log('WebSocket closed');
                    analysisComplete = true;

                    // Show final result
                    if (lastResult) {
                        displayResult(overlay, lastResult.probability);
                    }

                    resolve();
                };

                // Timeout after 60 seconds
                setTimeout(() => {
                    if (!analysisComplete) {
                        ws.close();
                        reject(new Error('Analysis timeout'));
                    }
                }, 60000);
            });

        } catch (error) {
            console.error('Failed to analyze downloadable audio:', error);
            throw error;
        }
    }

    function convertToMono(audioBuffer) {
        // Convert multi-channel audio to mono
        const numberOfChannels = audioBuffer.numberOfChannels;
        const length = audioBuffer.length;
        const mono = new Float32Array(length);

        if (numberOfChannels === 1) {
            return audioBuffer.getChannelData(0);
        }

        // Average all channels
        for (let i = 0; i < length; i++) {
            let sum = 0;
            for (let channel = 0; channel < numberOfChannels; channel++) {
                sum += audioBuffer.getChannelData(channel)[i];
            }
            mono[i] = sum / numberOfChannels;
        }

        return mono;
    }

    function resampleAudio(audioData, fromSampleRate, toSampleRate) {
        // Simple linear interpolation resampling
        const ratio = toSampleRate / fromSampleRate;
        const newLength = Math.round(audioData.length * ratio);
        const resampled = new Float32Array(newLength);

        for (let i = 0; i < newLength; i++) {
            const originalIndex = i / ratio;
            const index = Math.floor(originalIndex);
            const fraction = originalIndex - index;

            if (index < audioData.length - 1) {
                // Linear interpolation
                resampled[i] = audioData[index] * (1 - fraction) +
                              audioData[index + 1] * fraction;
            } else {
                resampled[i] = audioData[index];
            }
        }

        return resampled;
    }

    async function convertToWav(arrayBuffer, contentType) {
        // This function is now replaced by Web Audio API processing
        // Keeping for compatibility
        return arrayBuffer;
    }

    function removeOverlays() {
        try {
            document.querySelectorAll('.deepfake-overlay').forEach(el => el.remove());
            document.querySelectorAll('audio[data-deepfake-checked]').forEach(audio => {
                audio.removeAttribute('data-deepfake-checked');
            });
        } catch (e) {
            console.error('Failed to remove overlays:', e);
        }
    }

})(); // Close the IIFE