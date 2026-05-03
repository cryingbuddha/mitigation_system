let selectedFile = null;
let serverUrl = 'http://localhost:8000';

// DOM elements
const audioInput = document.getElementById('audio-input');
const analyzeBtn = document.getElementById('analyze-btn');
const loadingDiv = document.getElementById('loading');
const resultDiv = document.getElementById('result');
const errorDiv = document.getElementById('error');
const errorMessage = document.getElementById('error-message');
const statusDiv = document.getElementById('status');
const statusText = document.getElementById('status-text');
const statusIcon = document.getElementById('status-icon');
const serverUrlInput = document.getElementById('server-url');
const testServerBtn = document.getElementById('test-server');
const selectedFileName = document.getElementById('selected-file');
const fileNameDiv = document.getElementById('file-name');
const errorCloseBtn = document.getElementById('error-close');
const autoDetectToggle = document.getElementById('auto-detect-toggle');

// Load server URL from storage
chrome.storage.local.get(['serverUrl', 'autoDetect'], (data) => {
    if (data.serverUrl) {
        serverUrl = data.serverUrl;
        serverUrlInput.value = serverUrl;
    }
    autoDetectToggle.checked = data.autoDetect || false;
    checkServerStatus();
});

// Save server URL when changed
serverUrlInput.addEventListener('change', (e) => {
    serverUrl = e.target.value;
    chrome.storage.local.set({ serverUrl });
    checkServerStatus();
});

// Auto-detect toggle
autoDetectToggle.addEventListener('change', (e) => {
    chrome.storage.local.set({ autoDetect: e.target.checked });
});

// Test server connection
testServerBtn.addEventListener('click', checkServerStatus);

// File input change
audioInput.addEventListener('change', (e) => {
    selectedFile = e.target.files[0];
    if (selectedFile) {
        selectedFileName.textContent = selectedFile.name;
        fileNameDiv.style.display = 'block';
        analyzeBtn.disabled = false;
    }
});

// Analyze button click
analyzeBtn.addEventListener('click', analyzeAudio);

// Error close button
errorCloseBtn.addEventListener('click', () => {
    errorDiv.style.display = 'none';
});

// Check server status on load
window.addEventListener('load', checkServerStatus);

async function checkServerStatus() {
    try {
        const response = await fetch(`${serverUrl}/api/health`, {
            method: 'GET',
            mode: 'cors',
        });
        
        if (response.ok) {
            statusDiv.className = 'status online';
            statusIcon.textContent = '✅';
            statusText.textContent = 'Server connected';
            analyzeBtn.disabled = !selectedFile;
        } else {
            setOfflineStatus();
        }
    } catch (error) {
        setOfflineStatus();
    }
}

function setOfflineStatus() {
    statusDiv.className = 'status offline';
    statusIcon.textContent = '❌';
    statusText.textContent = 'Server offline - Start backend at http://localhost:8000';
    analyzeBtn.disabled = true;
}

async function analyzeAudio() {
    if (!selectedFile) {
        showError('Please select an audio file');
        return;
    }

    loadingDiv.style.display = 'block';
    resultDiv.style.display = 'none';
    errorDiv.style.display = 'none';

    try {
        const formData = new FormData();
        formData.append('file', selectedFile);

        const response = await fetch(`${serverUrl}/api/detect`, {
            method: 'POST',
            body: formData,
            mode: 'cors',
        });

        if (!response.ok) {
            throw new Error(`Server error: ${response.statusText}`);
        }

        const data = await response.json();
        displayResult(data.final_probability);

    } catch (error) {
        showError(`Analysis failed: ${error.message}\n\nMake sure the backend server is running: python app.py`);
    } finally {
        loadingDiv.style.display = 'none';
    }
}

function displayResult(probability) {
    resultDiv.style.display = 'block';

    const percentage = Math.round(probability * 100);
    const meterFill = document.getElementById('meter-fill');
    const probabilityText = document.getElementById('probability-text');
    const resultLabel = document.getElementById('result-label');
    const confidenceText = document.getElementById('confidence');

    // Animate meter fill
    setTimeout(() => {
        meterFill.style.width = percentage + '%';
    }, 100);

    probabilityText.textContent = percentage + '%';

    // Determine label
    let label = '';
    let confidence = '';

    if (percentage < 30) {
        label = '✅ REAL AUDIO';
        resultLabel.className = 'result-label real';
        confidence = `Very confident (${100 - percentage}% real)`;
    } else if (percentage < 70) {
        label = '⚠️ SUSPICIOUS';
        resultLabel.className = 'result-label suspicious';
        confidence = `Moderate confidence (${Math.abs(percentage - 50)}% uncertainty)`;
    } else {
        label = '❌ DEEPFAKE DETECTED';
        resultLabel.className = 'result-label fake';
        confidence = `High confidence (${percentage}% fake)`;
    }

    resultLabel.textContent = label;
    confidenceText.textContent = confidence;
}

function showError(message) {
    errorDiv.style.display = 'block';
    errorMessage.textContent = message;
    resultDiv.style.display = 'none';
    loadingDiv.style.display = 'none';
}
