const API_URL = 'http://localhost:5000';

document.addEventListener('DOMContentLoaded', () => {
    const emailInput = document.getElementById('emailInput');
    const analyzeBtn = document.getElementById('analyzeBtn');
    const btnText = document.getElementById('btnText');
    const loader = document.getElementById('loader');
    const resultArea = document.getElementById('resultArea');
    const resultLabel = document.getElementById('resultLabel');
    const resultIcon = document.getElementById('resultIcon');
    const riskScore = document.getElementById('riskScore');
    const riskBar = document.getElementById('riskBar');
    const resultDesc = document.getElementById('resultDesc');
    const apiStatus = document.getElementById('apiStatus');
    const errorArea = document.getElementById('errorArea');
    const errorText = document.getElementById('errorText');

    // Check API Status
    async function checkStatus() {
        try {
            const response = await fetch(`${API_URL}/health`);
            if (response.ok) {
                apiStatus.className = 'status-dot online';
                apiStatus.title = 'API is online';
            } else {
                throw new Error();
            }
        } catch (err) {
            apiStatus.className = 'status-dot offline';
            apiStatus.title = 'API is offline. Run python api.py';
        }
    }

    checkStatus();
    setInterval(checkStatus, 5000);

    // Load saved input
    chrome.storage.local.get(['lastInput'], (result) => {
        if (result.lastInput) {
            emailInput.value = result.lastInput;
        }
    });

    // Save input on change
    emailInput.addEventListener('input', () => {
        chrome.storage.local.set({ lastInput: emailInput.value });
    });

    analyzeBtn.addEventListener('click', async () => {
        const text = emailInput.value.trim();
        if (!text) return;

        // Reset UI
        errorArea.classList.add('hidden');
        resultArea.classList.add('hidden');
        analyzeBtn.disabled = true;
        btnText.classList.add('hidden');
        loader.classList.remove('hidden');

        try {
            const response = await fetch(`${API_URL}/predict`, {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({ text })
            });

            if (!response.ok) throw new Error('Failed to connect to API');

            const data = await response.json();
            showResult(data);
        } catch (err) {
            errorText.textContent = err.message || 'Error connecting to API. Is it running?';
            errorArea.classList.remove('hidden');
        } finally {
            analyzeBtn.disabled = false;
            btnText.classList.remove('hidden');
            loader.classList.add('hidden');
        }
    });

    function showResult(data) {
        const score = data.risk_score;
        riskScore.textContent = `${score}%`;
        riskBar.style.width = `${score}%`;

        // Dynamic colors based on score
        if (score >= 70) {
            riskBar.style.backgroundColor = '#ef4444'; // Danger red
            resultLabel.textContent = 'Phishing Detected';
            resultLabel.style.color = '#ef4444';
            resultIcon.textContent = '🚨';
            resultDesc.textContent = 'Warning! This email has high phishing indicators. Avoid clicking any links.';
        } else if (score >= 40) {
            riskBar.style.backgroundColor = '#f59e0b'; // Warning orange
            resultLabel.textContent = 'Suspicious';
            resultLabel.style.color = '#f59e0b';
            resultIcon.textContent = '⚠️';
            resultDesc.textContent = 'Be cautious. This email has some suspicious characteristics.';
        } else {
            riskBar.style.backgroundColor = '#10b981'; // Success green
            resultLabel.textContent = 'Looks Safe';
            resultLabel.style.color = '#10b981';
            resultIcon.textContent = '✅';
            resultDesc.textContent = 'No significant phishing threats were detected in this content.';
        }

        resultArea.classList.remove('hidden');
    }
});
