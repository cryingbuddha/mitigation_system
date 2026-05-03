/**
 * Waveform Display Component
 * ==========================
 * 
 * Real-time audio waveform visualization.
 */

import React, { useRef, useEffect, useState } from 'react';

function WaveformDisplay({ audioLevel = 0, isActive = false, history = [] }) {
  const canvasRef = useRef(null);
  const [waveformData, setWaveformData] = useState([]);
  
  // Update waveform data based on audio level
  useEffect(() => {
    if (!isActive) {
      setWaveformData([]);
      return;
    }
    
    setWaveformData(prev => {
      const newData = [...prev, audioLevel];
      // Keep last 100 samples
      if (newData.length > 100) {
        newData.shift();
      }
      return newData;
    });
  }, [audioLevel, isActive]);
  
  // Draw waveform
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    
    const ctx = canvas.getContext('2d');
    const width = canvas.width;
    const height = canvas.height;
    
    // Clear canvas
    ctx.fillStyle = '#1f2937'; // gray-800
    ctx.fillRect(0, 0, width, height);
    
    if (waveformData.length === 0) {
      // Draw placeholder line
      ctx.strokeStyle = '#4b5563'; // gray-600
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(0, height / 2);
      ctx.lineTo(width, height / 2);
      ctx.stroke();
      return;
    }
    
    // Draw waveform bars
    const barWidth = width / 100;
    const centerY = height / 2;
    
    waveformData.forEach((level, index) => {
      const barHeight = (level / 100) * (height * 0.8);
      const x = index * barWidth;
      
      // Gradient based on level
      let color;
      if (level < 30) {
        color = '#10b981'; // green
      } else if (level < 60) {
        color = '#f59e0b'; // yellow
      } else {
        color = '#ef4444'; // red
      }
      
      ctx.fillStyle = color;
      ctx.fillRect(
        x,
        centerY - barHeight / 2,
        barWidth - 1,
        barHeight
      );
    });
    
    // Draw center line
    ctx.strokeStyle = '#6b7280'; // gray-500
    ctx.lineWidth = 1;
    ctx.setLineDash([5, 5]);
    ctx.beginPath();
    ctx.moveTo(0, height / 2);
    ctx.lineTo(width, height / 2);
    ctx.stroke();
    ctx.setLineDash([]);
    
  }, [waveformData]);
  
  return (
    <div className="w-full">
      <div className="flex justify-between text-sm text-gray-400 mb-2">
        <span>Audio Waveform</span>
        <span className={isActive ? 'text-green-400' : 'text-gray-500'}>
          {isActive ? '● Recording' : '○ Idle'}
        </span>
      </div>
      <canvas
        ref={canvasRef}
        width={600}
        height={100}
        className="w-full h-24 rounded-lg border border-gray-700"
      />
      <div className="flex justify-between text-xs text-gray-500 mt-1">
        <span>0s</span>
        <span>{isActive ? 'Live' : 'Paused'}</span>
      </div>
    </div>
  );
}

export default WaveformDisplay;
