console.log("🛡️ Mitigation Extension v2 Active");

// ─── GMAIL EMAIL SCANNER ──────────────────────────────────────
// Monitors Gmail for email content and auto-scans for phishing
let lastScannedEmail = "";

function isGmail() {
  return window.location.hostname === "mail.google.com";
}

function isOutlook() {
  return window.location.hostname.includes("outlook.live.com") || 
         window.location.hostname.includes("outlook.office.com");
}

function extractEmailBody() {
  // Gmail: the email body lives inside specific divs
  if (isGmail()) {
    // Try multiple selectors Gmail uses
    const selectors = [
      '.a3s.aiL',           // Main email body
      '.ii.gt',             // Alternative body container  
      '[data-message-id]',  // Message container
      '.nH .adn .gs'        // Another variant
    ];
    for (const sel of selectors) {
      const el = document.querySelector(sel);
      if (el && el.innerText.trim().length > 20) {
        return el.innerText.trim();
      }
    }
  }

  // Outlook
  if (isOutlook()) {
    const el = document.querySelector('[role="document"]') || 
               document.querySelector('.wide-content-host');
    if (el) return el.innerText.trim();
  }

  return null;
}

function scanCurrentEmail() {
  if (!isGmail() && !isOutlook()) return;

  const emailText = extractEmailBody();
  if (!emailText || emailText.length < 30) return;

  // Don't re-scan the same email
  const emailHash = emailText.substring(0, 200);
  if (emailHash === lastScannedEmail) return;
  lastScannedEmail = emailHash;

  console.log("🛡️ Scanning email for phishing...");

  chrome.runtime.sendMessage({ type: 'ANALYZE_TEXT', text: emailText.substring(0, 2000) }, (response) => {
    if (chrome.runtime.lastError) return;
    if (!response) return;

    if (response.label === 'Phishing') {
      showPhishingAlert(response);
    }
  });
}

// Poll for new emails being opened (Gmail is a SPA, so MutationObserver is tricky)
if (isGmail() || isOutlook()) {
  setInterval(scanCurrentEmail, 3000);
}

// ─── RIGHT-CLICK IMAGE SCAN ──────────────────────────────────
function handleImageScan(srcUrl) {
  // Find the image element on the page
  const img = document.querySelector(`img[src="${srcUrl}"]`) ||
              findImageBySrc(srcUrl);

  if (!img) {
    showToast("Could not locate image on page.", "error");
    return;
  }

  // Show scanning indicator
  const overlay = showScanningOverlay(img);

  // Try canvas capture first
  const b64 = getBase64FromElement(img, false);

  if (b64) {
    // Send real pixel data to backend
    chrome.runtime.sendMessage({ type: 'ANALYZE_IMAGE', imageData: b64, filename: srcUrl }, (res) => {
      if (chrome.runtime.lastError) { removeScanningOverlay(overlay); return; }
      removeScanningOverlay(overlay);
      showImageResult(img, res);
    });
  } else {
    // CORS blocked — fetch the image via a temporary Image object
    fetchImageAsBase64(srcUrl).then(b64Fetched => {
      if (b64Fetched) {
        chrome.runtime.sendMessage({ type: 'ANALYZE_IMAGE', imageData: b64Fetched, filename: srcUrl }, (res) => {
          if (chrome.runtime.lastError) { removeScanningOverlay(overlay); return; }
          removeScanningOverlay(overlay);
          showImageResult(img, res);
        });
      } else {
        removeScanningOverlay(overlay);
        showToast("Could not analyze image (CORS restricted).", "error");
      }
    });
  }
}

function findImageBySrc(srcUrl) {
  const imgs = document.querySelectorAll('img');
  for (const img of imgs) {
    if (img.src === srcUrl || img.currentSrc === srcUrl) return img;
  }
  return null;
}

// ─── RIGHT-CLICK VIDEO SCAN ──────────────────────────────────
function handleVideoScan(srcUrl) {
  // Find any video on the page
  const video = document.querySelector('video');
  if (!video) {
    showToast("No video player found on this page.", "error");
    return;
  }

  const overlay = showScanningOverlay(video);
  const b64 = getBase64FromElement(video, true);

  if (b64) {
    chrome.runtime.sendMessage({ type: 'ANALYZE_IMAGE', imageData: b64, filename: 'video_frame.jpg' }, (res) => {
      if (chrome.runtime.lastError) { removeScanningOverlay(overlay); return; }
      removeScanningOverlay(overlay);
      showImageResult(video, res);
    });
  } else {
    removeScanningOverlay(overlay);
    showToast("Could not capture video frame (CORS restricted).", "error");
  }
}

// ─── UTILITIES ────────────────────────────────────────────────
function getBase64FromElement(el, isVideo) {
  try {
    const canvas = document.createElement('canvas');
    canvas.width = isVideo ? (el.videoWidth || 640) : (el.naturalWidth || el.width);
    canvas.height = isVideo ? (el.videoHeight || 360) : (el.naturalHeight || el.height);
    if (canvas.width === 0 || canvas.height === 0) return null;
    const ctx = canvas.getContext('2d');
    ctx.drawImage(el, 0, 0, canvas.width, canvas.height);
    return canvas.toDataURL('image/png');
  } catch (e) {
    return null;
  }
}

function fetchImageAsBase64(url) {
  return new Promise((resolve) => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => {
      try {
        const canvas = document.createElement('canvas');
        canvas.width = img.naturalWidth;
        canvas.height = img.naturalHeight;
        canvas.getContext('2d').drawImage(img, 0, 0);
        resolve(canvas.toDataURL('image/png'));
      } catch (e) { resolve(null); }
    };
    img.onerror = () => resolve(null);
    img.src = url;
  });
}

// ─── UI: PHISHING ALERT ──────────────────────────────────────
function showPhishingAlert(result) {
  // Remove any existing alert
  const existing = document.getElementById('mitigation-phishing-alert');
  if (existing) existing.remove();

  const signals = result.signals ? result.signals.join(' · ') : '';

  const alert = document.createElement('div');
  alert.id = 'mitigation-phishing-alert';
  alert.innerHTML = `
    <div style="display:flex;align-items:flex-start;gap:12px;">
      <div style="font-size:28px;line-height:1;">🚨</div>
      <div style="flex:1;">
        <div style="font-weight:700;font-size:15px;margin-bottom:4px;">Phishing Alert — ${result.risk_score}% Risk</div>
        <div style="font-size:12px;opacity:0.9;">This email contains suspicious patterns commonly found in phishing attacks.</div>
        ${signals ? `<div style="font-size:10px;opacity:0.7;margin-top:6px;">${signals}</div>` : ''}
      </div>
      <span id="close-phishing-alert" style="cursor:pointer;font-size:18px;opacity:0.7;line-height:1;">✕</span>
    </div>
  `;
  Object.assign(alert.style, {
    position: 'fixed', bottom: '20px', right: '20px', maxWidth: '380px',
    background: 'linear-gradient(135deg, #dc2626, #b91c1c)', color: 'white',
    padding: '16px 20px', borderRadius: '14px', zIndex: '100000',
    boxShadow: '0 20px 40px rgba(220,38,38,0.3)', fontFamily: 'system-ui, sans-serif',
    animation: 'slideUp 0.4s ease-out'
  });
  document.body.appendChild(alert);
  document.getElementById('close-phishing-alert').onclick = () => alert.remove();
  setTimeout(() => { if (alert.parentNode) alert.remove(); }, 15000);
}

// ─── UI: IMAGE/VIDEO RESULT OVERLAY ──────────────────────────
function showScanningOverlay(el) {
  const container = el.parentElement;
  if (!container) return null;
  if (getComputedStyle(container).position === 'static') container.style.position = 'relative';

  const overlay = document.createElement('div');
  overlay.className = 'mitigation-scan-overlay';
  Object.assign(overlay.style, {
    position: 'absolute', top: '0', left: '0', width: '100%', height: '100%',
    background: 'rgba(0,0,0,0.5)', display: 'flex', alignItems: 'center', justifyContent: 'center',
    zIndex: '9999', borderRadius: '8px', backdropFilter: 'blur(2px)'
  });
  overlay.innerHTML = `
    <div style="color:white;text-align:center;font-family:system-ui,sans-serif;">
      <div style="font-size:28px;animation:pulse 1s infinite;">🛡️</div>
      <div style="font-size:13px;font-weight:600;margin-top:6px;">Analyzing...</div>
    </div>
  `;
  container.appendChild(overlay);
  return overlay;
}

function removeScanningOverlay(overlay) {
  if (overlay && overlay.parentNode) overlay.remove();
}

function showImageResult(el, result) {
  if (!result || result.error) {
    showToast("Analysis failed: " + (result?.error || "Unknown error"), "error");
    return;
  }

  const container = el.parentElement;
  if (!container) return;
  if (getComputedStyle(container).position === 'static') container.style.position = 'relative';

  // Remove old badges
  container.querySelectorAll('.mitigation-result-badge').forEach(b => b.remove());

  const isThreat = result.label !== 'Likely Real';
  const badge = document.createElement('div');
  badge.className = 'mitigation-result-badge';

  const icon = isThreat ? '⚠️' : '✅';
  const bg = isThreat ? 'linear-gradient(135deg, #dc2626, #b91c1c)' : 'linear-gradient(135deg, #059669, #047857)';
  const scoreText = result.ai_score !== undefined ? `${result.ai_score}%` : '';

  badge.innerHTML = `<span>${icon} ${result.label}</span>${scoreText ? `<span style="margin-left:6px;opacity:0.8;font-size:10px;">${scoreText}</span>` : ''}`;
  Object.assign(badge.style, {
    position: 'absolute', top: '10px', left: '10px',
    background: bg, color: 'white',
    padding: '6px 12px', borderRadius: '8px',
    fontSize: '12px', fontWeight: '700', zIndex: '9999',
    fontFamily: 'system-ui, sans-serif',
    boxShadow: '0 4px 12px rgba(0,0,0,0.3)',
    pointerEvents: 'none'
  });

  container.appendChild(badge);

  // Show signals in a toast
  if (result.signals && result.signals.length > 0) {
    showToast(`${result.label}: ${result.signals.join(', ')}`, isThreat ? 'warning' : 'success');
  }
}

// ─── UI: TOAST NOTIFICATIONS ─────────────────────────────────
function showToast(msg, type = 'info') {
  const existing = document.getElementById('mitigation-toast');
  if (existing) existing.remove();

  const colors = {
    success: '#059669', warning: '#d97706', error: '#dc2626', info: '#6366f1'
  };

  const toast = document.createElement('div');
  toast.id = 'mitigation-toast';
  toast.innerHTML = `
    <div style="display:flex;align-items:center;gap:10px;">
      <span style="font-size:16px;">🛡️</span>
      <div style="font-size:12px;flex:1;">${msg}</div>
      <span onclick="this.parentElement.parentElement.remove()" style="cursor:pointer;opacity:0.7;">✕</span>
    </div>
  `;
  Object.assign(toast.style, {
    position: 'fixed', bottom: '20px', right: '20px', maxWidth: '350px',
    backgroundColor: colors[type], color: 'white',
    padding: '12px 16px', borderRadius: '10px', zIndex: '100000',
    boxShadow: '0 10px 25px rgba(0,0,0,0.15)', fontFamily: 'system-ui, sans-serif',
    animation: 'slideUp 0.3s ease-out'
  });
  document.body.appendChild(toast);
  setTimeout(() => { if (toast.parentNode) toast.remove(); }, 8000);
}

// ─── TEXT RESULT POPUP ────────────────────────────────────────
function showTextResult(result) {
  if (result.label === 'Phishing') {
    showPhishingAlert(result);
  } else {
    showToast(`✅ Content appears safe (Risk: ${result.risk_score}%)`, 'success');
  }
}

// ─── MESSAGE LISTENER ─────────────────────────────────────────
chrome.runtime.onMessage.addListener((request, sender, sendResponse) => {
  if (request.type === 'SCAN_IMAGE_URL') {
    handleImageScan(request.srcUrl);
  }
  if (request.type === 'SCAN_VIDEO_FRAME') {
    handleVideoScan(request.srcUrl);
  }
  if (request.type === 'SHOW_TEXT_RESULT') {
    showTextResult(request.result);
  }
});
