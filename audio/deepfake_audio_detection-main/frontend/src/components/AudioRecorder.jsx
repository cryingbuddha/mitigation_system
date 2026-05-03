/**
 * Audio Recorder Component
 * ========================
 * 
 * Handles microphone recording with WebSocket streaming.
 */

import React, { useState, useCallback, useRef, useEffect } from 'react';
import { Mic, MicOff, RefreshCw } from 'lucide-react';
import { AudioRecorder as AudioRecorderUtil } from '../utils/audioUtils';
import useWebSocket from '../hooks/useWebSocket';

function AudioRecorder({ onPrediction, onLevelChange, onStatusChange }) {
  const [isRecording, setIsRecording] = useState(false);
  const [status, setStatus] = useState('idle'); // idle, connecting, recording, error
  const [error, setError] = useState(null);
  
  const recorderRef = useRef(null);
  const { 
    isConnected, 
    prediction, 
    connect, 
    disconnect, 
    sendAudio, 
    reset 
  } = useWebSocket();
  
  // Forward prediction to parent
  useEffect(() => {
    if (prediction && onPrediction) {
      onPrediction(prediction);
    }
  }, [prediction, onPrediction]);
  
  // Update status
  useEffect(() => {
    if (onStatusChange) {
      onStatusChange(status);
    }
  }, [status, onStatusChange]);
  
  const startRecording = useCallback(async () => {
    try {
      setError(null);
      setStatus('connecting');
      
      // Connect WebSocket first
      await connect();
      
      // Initialize audio recorder
      recorderRef.current = new AudioRecorderUtil({
        sampleRate: 16000,
        onAudioData: (audioData) => {
          sendAudio(audioData);
        },
        onLevel: (level) => {
          if (onLevelChange) {
            onLevelChange(level);
          }
        },
        onError: (err) => {
          setError(err.message || 'Microphone access denied');
          setStatus('error');
        },
      });
      
      // Start recording
      const success = await recorderRef.current.start();
      
      if (success) {
        setIsRecording(true);
        setStatus('recording');
      } else {
        throw new Error('Failed to start recording');
      }
      
    } catch (err) {
      setError(err.message || 'Failed to start recording');
      setStatus('error');
      disconnect();
    }
  }, [connect, disconnect, sendAudio, onLevelChange]);
  
  const stopRecording = useCallback(() => {
    if (recorderRef.current) {
      recorderRef.current.stop();
      recorderRef.current = null;
    }
    
    disconnect();
    setIsRecording(false);
    setStatus('idle');
    
    if (onLevelChange) {
      onLevelChange(0);
    }
  }, [disconnect, onLevelChange]);
  
  const handleReset = useCallback(() => {
    reset();
    if (onPrediction) {
      onPrediction(null);
    }
  }, [reset, onPrediction]);
  
  const toggleRecording = useCallback(() => {
    if (isRecording) {
      stopRecording();
    } else {
      startRecording();
    }
  }, [isRecording, startRecording, stopRecording]);
  
  // Cleanup on unmount
  useEffect(() => {
    return () => {
      if (recorderRef.current) {
        recorderRef.current.stop();
      }
      disconnect();
    };
  }, [disconnect]);
  
  return (
    <div className="flex flex-col items-center gap-4">
      {/* Main record button */}
      <button
        onClick={toggleRecording}
        disabled={status === 'connecting'}
        className={`
          relative w-24 h-24 rounded-full 
          flex items-center justify-center
          transition-all duration-300
          ${isRecording 
            ? 'bg-red-500 hover:bg-red-600 ring-4 ring-red-500/50' 
            : 'bg-gray-700 hover:bg-gray-600'
          }
          ${status === 'connecting' ? 'opacity-50 cursor-wait' : ''}
          focus:outline-none focus:ring-4 focus:ring-blue-500/50
        `}
      >
        {/* Pulsing ring when recording */}
        {isRecording && (
          <span className="absolute inset-0 rounded-full bg-red-500 animate-ping opacity-25" />
        )}
        
        {status === 'connecting' ? (
          <RefreshCw className="w-10 h-10 text-white animate-spin" />
        ) : isRecording ? (
          <MicOff className="w-10 h-10 text-white" />
        ) : (
          <Mic className="w-10 h-10 text-white" />
        )}
      </button>
      
      {/* Status text */}
      <div className="text-center">
        <p className={`text-lg font-medium ${
          isRecording ? 'text-red-400' : 'text-gray-400'
        }`}>
          {status === 'connecting' && 'Connecting...'}
          {status === 'recording' && 'Recording'}
          {status === 'idle' && 'Click to start'}
          {status === 'error' && 'Error'}
        </p>
        
        {isRecording && (
          <p className="text-sm text-gray-500 mt-1">
            {isConnected ? 'Streaming to server' : 'Reconnecting...'}
          </p>
        )}
      </div>
      
      {/* Reset button (only show when recording) */}
      {isRecording && (
        <button
          onClick={handleReset}
          className="
            px-4 py-2 rounded-lg
            bg-gray-700 hover:bg-gray-600
            text-sm text-gray-300
            transition-colors
            flex items-center gap-2
          "
        >
          <RefreshCw className="w-4 h-4" />
          Reset
        </button>
      )}
      
      {/* Error message */}
      {error && (
        <div className="p-3 rounded-lg bg-red-500/20 border border-red-500/50 text-red-400 text-sm max-w-xs text-center">
          {error}
        </div>
      )}
    </div>
  );
}

export default AudioRecorder;
