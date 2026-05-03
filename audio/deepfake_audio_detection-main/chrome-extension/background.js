// Service worker for Chrome extension
// Handles background tasks and messaging

chrome.runtime.onInstalled.addListener(() => {
    console.log('Deepfake Detector extension installed');
    
    // Initialize storage
    chrome.storage.local.get('serverUrl', (data) => {
        if (!data.serverUrl) {
            chrome.storage.local.set({ serverUrl: 'http://localhost:8000' });
        }
    });
});

// Listen for messages from popup
chrome.runtime.onMessage.addListener((request, sender, sendResponse) => {
    if (request.action === 'analyze') {
        analyzeVideo(request.videoPath)
            .then(result => sendResponse({ success: true, result }))
            .catch(error => sendResponse({ success: false, error: error.message }));
        return true; // Keep channel open for async response
    }
});

async function analyzeVideo(videoPath) {
    // This can be expanded for more complex background tasks
    return new Promise((resolve, reject) => {
        resolve({ message: 'Analysis queued' });
    });
}
