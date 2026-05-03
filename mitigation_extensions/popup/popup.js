const BACKEND_URL = 'http://localhost:8000';

document.addEventListener('DOMContentLoaded', () => {
  checkBackendHealth();
  loadScanHistory();
});

// ─── BACKEND HEALTH CHECK ─────────────────────────────────────
async function checkBackendHealth() {
  const dot = document.getElementById('status-dot');
  const text = document.getElementById('status-text');
  try {
    const res = await fetch(`${BACKEND_URL}/health`, { signal: AbortSignal.timeout(3000) });
    if (res.ok) {
      dot.classList.remove('offline');
      dot.classList.add('online');
      text.textContent = 'Backend Online';
      text.style.color = '#10b981';
    } else {
      throw new Error('Not OK');
    }
  } catch (e) {
    dot.classList.remove('online');
    dot.classList.add('offline');
    text.textContent = 'Backend Offline';
    text.style.color = '#ef4444';
  }
}

// ─── LOAD SCAN HISTORY ────────────────────────────────────────
function loadScanHistory() {
  chrome.runtime.sendMessage({ type: 'GET_SCAN_DATA' }, (data) => {
    if (chrome.runtime.lastError || !data) return;

    const totalScans = data.totalScans || 0;
    const threatsFound = data.threatsFound || 0;
    const history = data.scanHistory || [];

    document.getElementById('total-scans').textContent = totalScans;
    document.getElementById('threats-found').textContent = threatsFound;
    document.getElementById('safe-count').textContent = Math.max(0, totalScans - threatsFound);

    renderHistory(history);
  });
}

function renderHistory(history) {
  const list = document.getElementById('history-list');

  if (!history || history.length === 0) {
    list.innerHTML = `
      <div class="empty-state">
        <div class="icon">&#x1F50D;</div>
        <div class="text">No scans yet</div>
        <div class="hint">Right-click any image, video, or text to get started</div>
      </div>
    `;
    return;
  }

  list.innerHTML = history.map(item => {
    const typeIcon = item.type === 'text' ? 'T' : item.type === 'image' ? 'I' : 'V';
    const typeClass = item.type === 'text' ? 'text-type' : item.type === 'image' ? 'image-type' : 'video-type';
    const threatClass = item.isThreat ? 'threat' : 'safe';
    const resultPrefix = item.isThreat ? '⚠' : '✓';

    return `
      <div class="history-item ${threatClass}">
        <div class="history-icon ${typeClass}">${typeIcon}</div>
        <div class="history-info">
          <div class="history-domain">${item.domain}</div>
          <div class="history-result">${resultPrefix} ${item.label} ${item.score ? `(${item.score}%)` : ''}</div>
        </div>
        <div class="history-time">${item.time}</div>
      </div>
    `;
  }).join('');
}
