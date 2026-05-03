import React, { useState, useEffect } from 'react';
import { 
  Shield, 
  MessageSquare, 
  Mic, 
  Image as ImageIcon, 
  AlertTriangle, 
  CheckCircle, 
  Activity, 
  Lock,
  Upload,
  Search,
  ChevronRight,
  RefreshCcw,
  Zap,
  BarChart3,
  Clock,
  ExternalLink,
  Server
} from 'lucide-react';
import axios from 'axios';
import { motion, AnimatePresence } from 'framer-motion';

const API_BASE = 'http://localhost:8000';

function App() {
  const [activeTab, setActiveTab] = useState('text');
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [inputText, setInputText] = useState('');
  const [imagePreview, setImagePreview] = useState(null);
  const [serverStatus, setServerStatus] = useState('checking'); // 'checking', 'online', 'offline'

  // Poll server status
  useEffect(() => {
    const checkServer = async () => {
      try {
        const response = await axios.get(`${API_BASE}/health`);
        if (response.data.status === 'online') {
          setServerStatus('online');
        } else {
          setServerStatus('offline');
        }
      } catch (err) {
        setServerStatus('offline');
      }
    };

    checkServer();
    const interval = setInterval(checkServer, 5000);
    return () => clearInterval(interval);
  }, []);

  const analyzeText = async () => {
    setLoading(true);
    setResult(null);
    const start = Date.now();
    try {
      const response = await axios.post(`${API_BASE}/api/text`, { text: inputText });
      const duration = (Date.now() - start) / 1000;
      setResult({ ...response.data, latency: duration, words: inputText.split(' ').length });
    } catch (err) {
      setResult({ error: "Failed to analyze text. Backend may be offline." });
    }
    setLoading(false);
  };

  const analyzeAudio = async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    
    setLoading(true);
    setResult(null);
    const start = Date.now();
    const formData = new FormData();
    formData.append('file', file);
    
    try {
      const response = await axios.post(`${API_BASE}/api/audio`, formData);
      const duration = (Date.now() - start) / 1000;
      setResult({ ...response.data, latency: duration, fileName: file.name, fileSize: (file.size / 1024).toFixed(2) + ' KB' });
    } catch (err) {
      setResult({ error: "Audio analysis failed." });
    }
    setLoading(false);
  };

  const analyzeVisual = async (e) => {
    const file = e.target.files[0];
    if (!file) return;

    const reader = new FileReader();
    reader.onloadend = async () => {
      setImagePreview(reader.result);
      setLoading(true);
      setResult(null);
      const start = Date.now();
      try {
        const response = await axios.post(`${API_BASE}/api/visual`, { 
          image_data: reader.result,
          filename: file.name
        });
        const duration = (Date.now() - start) / 1000;
        setResult({ ...response.data, latency: duration, format: file.type.split('/')[1].toUpperCase() });
      } catch (err) {
        setResult({ error: "Visual analysis failed." });
      }
      setLoading(false);
    };
    reader.readAsDataURL(file);
  };

  return (
    <div className="app-container">
      <header style={{ marginBottom: '3rem', display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '1.25rem' }}>
          <div style={{ 
            background: 'linear-gradient(135deg, var(--primary-color), #818cf8)', 
            width: '52px', 
            height: '52px', 
            borderRadius: '14px', 
            display: 'flex', 
            alignItems: 'center', 
            justifyContent: 'center',
            color: 'white',
            boxShadow: '0 8px 16px -4px var(--primary-glow)'
          }}>
            <Shield size={28} strokeWidth={2.5} />
          </div>
          <div>
            <h1 style={{ fontSize: '1.85rem', fontWeight: 800, letterSpacing: '-0.03em', color: 'var(--text-primary)' }}>
              MITIGATION <span style={{ color: 'var(--primary-color)' }}>SYSTEM</span>
            </h1>
            <p style={{ color: 'var(--text-secondary)', fontSize: '0.875rem', fontWeight: 500 }}>AI threat detection system</p>
          </div>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem', padding: '0.5rem 1rem', borderRadius: '2rem', background: 'white', border: '1px solid var(--border-color)' }}>
          <div style={{ 
            width: '10px', 
            height: '10px', 
            borderRadius: '50%', 
            background: serverStatus === 'online' ? 'var(--success-color)' : serverStatus === 'offline' ? 'var(--alert-color)' : '#94a3b8',
            boxShadow: serverStatus === 'online' ? '0 0 8px var(--success-color)' : 'none'
          }}></div>
          <span style={{ fontSize: '0.875rem', fontWeight: 600, color: 'var(--text-secondary)' }}>
            {serverStatus === 'online' ? 'BACKEND ONLINE' : serverStatus === 'offline' ? 'BACKEND OFFLINE' : 'CHECKING SERVER...'}
          </span>
        </div>
      </header>

      <main style={{ display: 'grid', gridTemplateColumns: '320px 1fr', gap: '2rem' }}>
        <aside style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
          <TabButton 
            active={activeTab === 'text'} 
            onClick={() => { setActiveTab('text'); setResult(null); }}
            icon={<MessageSquare size={20} />}
            label="Phishing Detection"
            description="Neural text pattern analysis"
          />
          <TabButton 
            active={activeTab === 'audio'} 
            onClick={() => { setActiveTab('audio'); setResult(null); }}
            icon={<Mic size={20} />}
            label="Deepfake Voice"
            description="Acoustic biometric verification"
          />
          <TabButton 
            active={activeTab === 'visual'} 
            onClick={() => { setActiveTab('visual'); setResult(null); }}
            icon={<ImageIcon size={20} />}
            label="AI Visual Guard"
            description="Pixel-level synthetic detection"
          />
          
          <div className="glass-card" style={{ marginTop: '2rem', padding: '1.5rem', background: 'white' }}>
            <h4 style={{ fontSize: '0.875rem', fontWeight: 700, marginBottom: '1rem', color: 'var(--text-primary)', display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
              <Zap size={16} color="var(--primary-color)" /> ACTIVE PROTECTIONS
            </h4>
            <div style={{ display: 'flex', flexDirection: 'column', gap: '0.75rem' }}>
              <ProtectionItem label="Email Phishing" status="Active" />
              <ProtectionItem label="Voice Spoofing" status="Active" />
              <ProtectionItem label="Deepfake Media" status="Active" />
            </div>
          </div>
        </aside>

        <section className="glass-card" style={{ minHeight: '600px', display: 'flex', flexDirection: 'column' }}>
          <div style={{ flex: 1 }}>
            <AnimatePresence mode="wait">
              <motion.div
                key={activeTab}
                initial={{ opacity: 0, y: 10 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -10 }}
                transition={{ duration: 0.2 }}
              >
                {activeTab === 'text' && (
                  <div>
                    <h2 style={{ marginBottom: '0.5rem' }}>Text Analysis Engine</h2>
                    <p style={{ color: 'var(--text-secondary)', marginBottom: '1.5rem' }}>Paste content to check for social engineering and phishing patterns.</p>
                    <textarea 
                      className="input-field" 
                      placeholder="Paste suspicious text here..."
                      style={{ height: '180px', resize: 'none', marginBottom: '1.5rem', border: '1.5px solid var(--border-color)' }}
                      value={inputText}
                      onChange={(e) => setInputText(e.target.value)}
                    />
                    <button className="btn btn-primary" onClick={analyzeText} disabled={loading || !inputText}>
                      {loading ? <RefreshCcw className="animate-spin" /> : <Search size={20} />}
                      Run Deep Scan
                    </button>
                  </div>
                )}

                {activeTab === 'audio' && (
                  <div style={{ textAlign: 'center', padding: '4rem 2rem' }}>
                    <div style={{ width: '80px', height: '80px', background: 'var(--primary-glow)', borderRadius: '2rem', display: 'flex', alignItems: 'center', justifyContent: 'center', margin: '0 auto 2rem' }}>
                      <Mic size={40} color="var(--primary-color)" />
                    </div>
                    <h2 style={{ marginBottom: '0.5rem' }}>Voice Biometric Check</h2>
                    <p style={{ color: 'var(--text-secondary)', marginBottom: '2.5rem' }}>Upload voice samples to detect synthetic speech or AI cloning.</p>
                    <label className="btn btn-primary" style={{ cursor: 'pointer', padding: '1rem 2rem' }}>
                      <Upload size={20} />
                      Choose Audio File
                      <input type="file" accept="audio/*" style={{ display: 'none' }} onChange={analyzeAudio} />
                    </label>
                  </div>
                )}

                {activeTab === 'visual' && (
                  <div style={{ textAlign: 'center', padding: '4rem 2rem' }}>
                    <div style={{ width: '80px', height: '80px', background: 'var(--primary-glow)', borderRadius: '2rem', display: 'flex', alignItems: 'center', justifyContent: 'center', margin: '0 auto 2rem' }}>
                      <ImageIcon size={40} color="var(--primary-color)" />
                    </div>
                    <h2 style={{ marginBottom: '0.5rem' }}>Media Authenticity Guard</h2>
                    <p style={{ color: 'var(--text-secondary)', marginBottom: '2.5rem' }}>Scan images and video frames for GAN or Diffusion artifacts.</p>
                    <label className="btn btn-primary" style={{ cursor: 'pointer', padding: '1rem 2rem' }}>
                      <Upload size={20} />
                      Select Media File
                      <input type="file" accept="image/*,video/*" style={{ display: 'none' }} onChange={analyzeVisual} />
                    </label>
                  </div>
                )}
              </motion.div>
            </AnimatePresence>
          </div>

          {loading && (
            <div style={{ marginTop: '2rem' }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '0.5rem', fontSize: '0.875rem' }}>
                <span style={{ fontWeight: 600, color: 'var(--primary-color)' }}>ANALYZING NEURAL PATTERNS...</span>
                <span>Wait a moment</span>
              </div>
              <div style={{ height: '6px', background: '#e2e8f0', borderRadius: '3px', overflow: 'hidden' }}>
                <motion.div 
                  initial={{ width: '0%' }}
                  animate={{ width: '100%' }}
                  transition={{ duration: 1.5, repeat: Infinity }}
                  style={{ height: '100%', background: 'var(--primary-color)' }}
                />
              </div>
            </div>
          )}

          {result && (
            <motion.div 
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              style={{ 
                marginTop: '2rem', 
                padding: '1.5rem', 
                borderRadius: '1.25rem', 
                background: (result.label === 'Safe' || result.label === 'Likely Real' || result.label === 'REAL') ? 'rgba(5, 150, 105, 0.05)' : 'rgba(220, 38, 38, 0.05)',
                border: '1px solid ' + ((result.label === 'Safe' || result.label === 'Likely Real' || result.label === 'REAL') ? 'rgba(5, 150, 105, 0.2)' : 'rgba(220, 38, 38, 0.2)')
              }}
            >
              {result.error ? (
                <div style={{ color: 'var(--alert-color)', display: 'flex', alignItems: 'center', gap: '0.75rem' }}>
                  <AlertTriangle size={24} /> 
                  <div>
                    <div style={{ fontWeight: 700 }}>Analysis Interrupted</div>
                    <div style={{ fontSize: '0.875rem' }}>{result.error}</div>
                  </div>
                </div>
              ) : (
                <div>
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', marginBottom: '1.5rem' }}>
                    <div style={{ display: 'flex', alignItems: 'center', gap: '1rem' }}>
                      { (result.label === 'Safe' || result.label === 'Likely Real' || result.label === 'REAL') ? (
                        <div style={{ background: 'var(--success-color)', padding: '0.75rem', borderRadius: '1rem', color: 'white' }}>
                          <CheckCircle size={28} />
                        </div>
                      ) : (
                        <div style={{ background: 'var(--alert-color)', padding: '0.75rem', borderRadius: '1rem', color: 'white' }}>
                          <AlertTriangle size={28} />
                        </div>
                      )}
                      <div>
                        <div style={{ fontSize: '0.75rem', fontWeight: 700, color: 'var(--text-secondary)', textTransform: 'uppercase' }}>Classification</div>
                        <div style={{ fontSize: '1.5rem', fontWeight: 800 }}>{result.label}</div>
                      </div>
                    </div>
                    <div style={{ textAlign: 'right' }}>
                      <div style={{ fontSize: '0.75rem', fontWeight: 700, color: 'var(--text-secondary)', textTransform: 'uppercase' }}>Confidence Score</div>
                      <div style={{ fontSize: '1.5rem', fontWeight: 800, color: (result.label === 'Safe' || result.label === 'Likely Real' || result.label === 'REAL') ? 'var(--success-color)' : 'var(--alert-color)' }}>
                        {result.risk_score || result.ai_score || (result.probability ? (result.probability * 100).toFixed(1) : 'N/A')}%
                      </div>
                    </div>
                  </div>

                  <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: '1rem', paddingTop: '1.5rem', borderTop: '1px solid rgba(0,0,0,0.05)' }}>
                    <MetricBox icon={<Clock size={16} />} label="Latency" value={`${result.latency.toFixed(3)}s`} />
                    {activeTab === 'text' && <MetricBox icon={<BarChart3 size={16} />} label="Word Count" value={result.words} />}
                    {activeTab === 'audio' && <MetricBox icon={<Lock size={16} />} label="File Size" value={result.fileSize} />}
                    {activeTab === 'visual' && <MetricBox icon={<ImageIcon size={16} />} label="Format" value={result.format} />}
                    <MetricBox 
                      icon={<Server size={16} />} 
                      label="Engine" 
                      value={
                        activeTab === 'text' ? 'DistilBERT-Phish' : 
                        activeTab === 'audio' ? 'Wav2Vec2-XLSR' : 
                        'MesoNet-CNN'
                      } 
                    />
                  </div>
                </div>
              )}
            </motion.div>
          )}
        </section>
      </main>

      <style>{`
        .animate-spin {
          animation: spin 1s linear infinite;
        }
        @keyframes spin {
          from { transform: rotate(0deg); }
          to { transform: rotate(360deg); }
        }
      `}</style>
    </div>
  );
}

function TabButton({ active, onClick, icon, label, description }) {
  return (
    <button 
      onClick={onClick}
      style={{
        display: 'flex',
        alignItems: 'center',
        gap: '1rem',
        padding: '1.25rem',
        borderRadius: '1.25rem',
        border: '1px solid ' + (active ? 'var(--primary-color)' : 'var(--border-color)'),
        background: active ? 'white' : 'transparent',
        textAlign: 'left',
        cursor: 'pointer',
        transition: 'var(--transition)',
        width: '100%',
        color: active ? 'var(--text-primary)' : 'var(--text-secondary)',
        boxShadow: active ? '0 10px 20px -10px var(--primary-glow)' : 'none'
      }}
    >
      <div style={{ 
        background: active ? 'var(--primary-color)' : 'var(--bg-color)', 
        padding: '0.5rem', 
        borderRadius: '0.75rem',
        color: active ? 'white' : 'var(--text-secondary)'
      }}>
        {icon}
      </div>
      <div>
        <div style={{ fontWeight: 700, fontSize: '0.95rem' }}>{label}</div>
        <div style={{ fontSize: '0.75rem', opacity: 0.8 }}>{description}</div>
      </div>
    </button>
  );
}

function MetricBox({ icon, label, value }) {
  return (
    <div style={{ padding: '1rem', background: 'rgba(0,0,0,0.02)', borderRadius: '1rem', border: '1px solid rgba(0,0,0,0.03)' }}>
      <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', fontSize: '0.75rem', color: 'var(--text-secondary)', marginBottom: '0.25rem', fontWeight: 600 }}>
        {icon} {label}
      </div>
      <div style={{ fontWeight: 800, fontSize: '1rem', color: 'var(--text-primary)' }}>{value}</div>
    </div>
  );
}

function ProtectionItem({ label, status }) {
  return (
    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', fontSize: '0.875rem' }}>
      <span style={{ color: 'var(--text-secondary)' }}>{label}</span>
      <span style={{ color: 'var(--success-color)', fontWeight: 700, fontSize: '0.75rem', display: 'flex', alignItems: 'center', gap: '0.25rem' }}>
        <div style={{ width: '6px', height: '6px', borderRadius: '50%', background: 'var(--success-color)' }}></div>
        {status}
      </span>
    </div>
  );
}

export default App;
