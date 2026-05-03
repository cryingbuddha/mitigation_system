const BACKEND_URL = 'http://localhost:8000';

// ─── CONTEXT MENUS ────────────────────────────────────────────
chrome.runtime.onInstalled.addListener(() => {
  chrome.contextMenus.create({
    id: "scanImage",
    title: "🛡️ Scan this image for deepfakes",
    contexts: ["image"]
  });
  chrome.contextMenus.create({
    id: "scanVideo",
    title: "🛡️ Scan this video frame",
    contexts: ["video"]
  });
  chrome.contextMenus.create({
    id: "scanText",
    title: "🛡️ Scan selected text for phishing",
    contexts: ["selection"]
  });

  // Initialize counters
  chrome.storage.local.set({ scanHistory: [], totalScans: 0, threatsFound: 0 });
});

// ─── CONTEXT MENU CLICKS ──────────────────────────────────────
chrome.contextMenus.onClicked.addListener((info, tab) => {
  if (info.menuItemId === "scanImage") {
    // Send the image URL to the content script to capture and analyze
    chrome.tabs.sendMessage(tab.id, {
      type: 'SCAN_IMAGE_URL',
      srcUrl: info.srcUrl
    });
  }
  if (info.menuItemId === "scanVideo") {
    chrome.tabs.sendMessage(tab.id, {
      type: 'SCAN_VIDEO_FRAME',
      srcUrl: info.srcUrl
    });
  }
  if (info.menuItemId === "scanText") {
    analyzeText(info.selectionText).then(result => {
      addToHistory(tab.url, 'text', result);
      chrome.tabs.sendMessage(tab.id, {
        type: 'SHOW_TEXT_RESULT',
        result: result
      });
    });
  }
});

// ─── MESSAGE HANDLER ──────────────────────────────────────────
chrome.runtime.onMessage.addListener((request, sender, sendResponse) => {
  if (request.type === 'ANALYZE_TEXT') {
    analyzeText(request.text).then(result => {
      if (sender.tab) addToHistory(sender.tab.url, 'text', result);
      sendResponse(result);
    });
    return true;
  }
  if (request.type === 'ANALYZE_IMAGE') {
    analyzeImage(request.imageData, request.filename).then(result => {
      if (sender.tab) addToHistory(sender.tab.url, 'image', result);
      sendResponse(result);
    });
    return true;
  }
  if (request.type === 'GET_SCAN_DATA') {
    chrome.storage.local.get(['scanHistory', 'totalScans', 'threatsFound'], (data) => {
      sendResponse(data);
    });
    return true;
  }
});

// ─── SCAN HISTORY STORAGE ─────────────────────────────────────
function addToHistory(pageUrl, scanType, result) {
  chrome.storage.local.get(['scanHistory', 'totalScans', 'threatsFound'], (data) => {
    let history = data.scanHistory || [];
    let totalScans = (data.totalScans || 0) + 1;
    let threatsFound = data.threatsFound || 0;

    const isThreat = (scanType === 'text' && result.label === 'Phishing') ||
                     (scanType === 'image' && result.label !== 'Likely Real');

    if (isThreat) threatsFound++;

    // Parse domain from URL
    let domain = 'unknown';
    try { domain = new URL(pageUrl).hostname; } catch(e) {}

    history.unshift({
      domain: domain,
      type: scanType,
      label: result.label || 'Unknown',
      score: result.risk_score || result.ai_score || 0,
      time: new Date().toLocaleTimeString(),
      isThreat: isThreat
    });

    // Keep only last 20 entries
    history = history.slice(0, 20);

    chrome.storage.local.set({ scanHistory: history, totalScans, threatsFound });
  });
}

// ─── API CALLS ────────────────────────────────────────────────
async function analyzeText(text) {
  try {
    const response = await fetch(`${BACKEND_URL}/api/text`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text })
    });
    return await response.json();
  } catch (error) {
    return { error: 'Backend unreachable', label: 'Error' };
  }
}

async function analyzeImage(imageData, filename) {
  try {
    const response = await fetch(`${BACKEND_URL}/api/visual`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ image_data: imageData, filename: filename || '' })
    });
    return await response.json();
  } catch (error) {
    return { error: 'Backend unreachable', label: 'Error' };
  }
}
