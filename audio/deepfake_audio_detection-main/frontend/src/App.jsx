/**
 * Main Application Component
 * ==========================
 * 
 * Real-Time Deepfake Voice Detection System
 */

import React, { useState, useEffect } from 'react';
import { Mic, Upload, Shield, Activity, Wifi, WifiOff, AlertTriangle } from 'lucide-react';
import AudioRecorder from './components/AudioRecorder';
import ProbabilityMeter from './components/ProbabilityMeter';
import WaveformDisplay from './components/WaveformDisplay';
import FileUploader from './components/FileUploader';
import { checkHealth } from './utils/audioUtils';

// Tab component
function Tab({ active, onClick, icon: Icon, children }) {
  return (
    <button
      onClick={onClick}
      className={`
        flex items-center gap-2 px-4 py-2 rounded-lg
        transition-all duration-200
        ${active 
          ? 'bg-blue-600 text-white' 
          : 'bg-gray-800 text-gray-400 hover:bg-gray-700 hover:text-gray-300'
        }
      `}
    >
      <Icon className="w-4 h-4" />
      {children}
    </button>
  );
}

function App() {
  const [activeTab, setActiveTab] = useState('realtime'); // 'realtime' or 'upload'
  const [prediction, setPrediction] = useState(null);
  const [audioLevel, setAudioLevel] = useState(0);
  const [recordingStatus, setRecordingStatus] = useState('idle');
  const [serverStatus, setServerStatus] = useState('checking'); // checking, online, offline
  const [predictionHistory, setPredictionHistory] = useState([]);
  
  // Check server health on mount
  useEffect(() => {
    const checkServer = async () => {
      const isHealthy = await checkHealth();
      setServerStatus(isHealthy ? 'online' : 'offline');
    };
    
    checkServer();
    
    // Check every 30 seconds
    const interval = setInterval(checkServer, 30000);
    return () => clearInterval(interval);
  }, []);
  
  // Handle prediction updates
  const handlePrediction = (pred) => {
    setPrediction(pred);
    
    if (pred) {
      setPredictionHistory(prev => {
        const newHistory = [...prev, {
          probability: pred.smoothedProbability || pred.probability,
          timestamp: Date.now()
        }];
        // Keep last 50 predictions
        return newHistory.slice(-50);
      });
    }
  };
  
  // Handle file analysis result
  const handleFileResult = (result) => {
    setPrediction({
      probability: result.final_probability,
      smoothedProbability: result.final_probability,
      label: result.final_prediction,
      confidence: result.final_confidence,
    });
  };
  
  return (
    <div className="min-h-screen bg-gray-900">
      {/* Header */}
      <header className="border-b border-gray-800">
        <div className="container mx-auto px-4 py-4">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-3">
              <Shield className="w-8 h-8 text-blue-500" />
              <div>
                <h1 className="text-xl font-bold text-white">Deepfake Voice Detector</h1>
                <p className="text-sm text-gray-500">Real-time AI-powered audio analysis</p>
              </div>
            </div>
            
            {/* Server status */}
            <div className={`
              flex items-center gap-2 px-3 py-1.5 rounded-full text-sm
              ${serverStatus === 'online' ? 'bg-green-500/20 text-green-400' : ''}
              ${serverStatus === 'offline' ? 'bg-red-500/20 text-red-400' : ''}
              ${serverStatus === 'checking' ? 'bg-gray-700 text-gray-400' : ''}
            `}>
              {serverStatus === 'online' && <Wifi className="w-4 h-4" />}
              {serverStatus === 'offline' && <WifiOff className="w-4 h-4" />}
              {serverStatus === 'checking' && <Activity className="w-4 h-4 animate-pulse" />}
              <span>
                {serverStatus === 'online' && 'Server Online'}
                {serverStatus === 'offline' && 'Server Offline'}
                {serverStatus === 'checking' && 'Checking...'}
              </span>
            </div>
          </div>
        </div>
      </header>
      
      {/* Server offline warning */}
      {serverStatus === 'offline' && (
        <div className="bg-red-500/20 border-b border-red-500/50">
          <div className="container mx-auto px-4 py-3 flex items-center gap-3 text-red-400">
            <AlertTriangle className="w-5 h-5 flex-shrink-0" />
            <p className="text-sm">
              Cannot connect to the server. Please ensure the backend is running on port 8000.
            </p>
          </div>
        </div>
      )}
      
      {/* Main content */}
      <main className="container mx-auto px-4 py-8">
        {/* Tabs */}
        <div className="flex justify-center gap-2 mb-8">
          <Tab 
            active={activeTab === 'realtime'} 
            onClick={() => setActiveTab('realtime')}
            icon={Mic}
          >
            Real-time Detection
          </Tab>
          <Tab 
            active={activeTab === 'upload'} 
            onClick={() => setActiveTab('upload')}
            icon={Upload}
          >
            File Upload
          </Tab>
        </div>
        
        {/* Content area */}
        <div className="max-w-4xl mx-auto">
          {activeTab === 'realtime' ? (
            // Real-time detection view
            <div className="grid md:grid-cols-2 gap-8">
              {/* Left column - Controls */}
              <div className="space-y-6">
                {/* Audio recorder */}
                <div className="p-6 rounded-2xl bg-gray-800/50 border border-gray-700">
                  <h2 className="text-lg font-semibold text-white mb-6 text-center">
                    Microphone Input
                  </h2>
                  <AudioRecorder
                    onPrediction={handlePrediction}
                    onLevelChange={setAudioLevel}
                    onStatusChange={setRecordingStatus}
                  />
                </div>
                
                {/* Waveform */}
                <div className="p-6 rounded-2xl bg-gray-800/50 border border-gray-700">
                  <WaveformDisplay
                    audioLevel={audioLevel}
                    isActive={recordingStatus === 'recording'}
                  />
                </div>
              </div>
              
              {/* Right column - Results */}
              <div className="p-6 rounded-2xl bg-gray-800/50 border border-gray-700">
                <h2 className="text-lg font-semibold text-white mb-6 text-center">
                  Detection Result
                </h2>
                
                <ProbabilityMeter
                  probability={prediction?.smoothedProbability || prediction?.probability || 0.5}
                  label={prediction?.label || 'WAITING'}
                  confidence={prediction?.confidence || 0}
                />
                
                {/* Stats */}
                {prediction && (
                  <div className="mt-6 pt-6 border-t border-gray-700">
                    <div className="grid grid-cols-2 gap-4 text-sm">
                      <div className="text-center">
                        <p className="text-gray-500">Latency</p>
                        <p className="text-white font-medium">
                          {prediction.latency ? `${Math.round(prediction.latency)}ms` : '-'}
                        </p>
                      </div>
                      <div className="text-center">
                        <p className="text-gray-500">Chunks</p>
                        <p className="text-white font-medium">
                          {prediction.chunkNumber || '-'}
                        </p>
                      </div>
                    </div>
                  </div>
                )}
              </div>
            </div>
          ) : (
            // File upload view
            <div className="flex flex-col items-center">
              <div className="p-6 rounded-2xl bg-gray-800/50 border border-gray-700 w-full max-w-xl">
                <h2 className="text-lg font-semibold text-white mb-6 text-center">
                  Upload Audio File
                </h2>
                <FileUploader onResult={handleFileResult} />
              </div>
              
              {/* Result display for file upload */}
              {prediction && activeTab === 'upload' && (
                <div className="mt-8 p-6 rounded-2xl bg-gray-800/50 border border-gray-700">
                  <ProbabilityMeter
                    probability={prediction.probability}
                    label={prediction.label}
                    confidence={prediction.confidence}
                  />
                </div>
              )}
            </div>
          )}
        </div>
        
        {/* How it works section */}
        <div className="max-w-4xl mx-auto mt-12">
          <h2 className="text-xl font-semibold text-white text-center mb-6">
            How It Works
          </h2>
          
          <div className="grid md:grid-cols-4 gap-4">
            {[
              { 
                step: '1', 
                title: 'Audio Input', 
                desc: 'Record live audio or upload a file' 
              },
              { 
                step: '2', 
                title: 'Chunking', 
                desc: '2.5s overlapping audio segments' 
              },
              { 
                step: '3', 
                title: 'AI Analysis', 
                desc: 'Wav2Vec2 feature extraction' 
              },
              { 
                step: '4', 
                title: 'Detection', 
                desc: 'Real-time fake probability' 
              },
            ].map((item) => (
              <div key={item.step} className="text-center p-4">
                <div className="w-10 h-10 rounded-full bg-blue-600 text-white font-bold flex items-center justify-center mx-auto mb-3">
                  {item.step}
                </div>
                <h3 className="font-medium text-white mb-1">{item.title}</h3>
                <p className="text-sm text-gray-500">{item.desc}</p>
              </div>
            ))}
          </div>
        </div>
      </main>
      
      {/* Footer */}
      <footer className="border-t border-gray-800 py-6 mt-12">
        <div className="container mx-auto px-4 text-center text-gray-500 text-sm">
          <p>Deepfake Voice Detection System • Powered by Wav2Vec2</p>
          <p className="mt-1">Built for real-time, CPU-friendly inference</p>
        </div>
      </footer>
    </div>
  );
}

export default App;
