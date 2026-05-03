/**
 * Custom React hook for WebSocket streaming
 */

import { useState, useEffect, useCallback, useRef } from 'react';

const WS_URL = 'ws://localhost:8000/ws/stream';

export function useWebSocket() {
  const [isConnected, setIsConnected] = useState(false);
  const [prediction, setPrediction] = useState(null);
  const [error, setError] = useState(null);
  const [sessionInfo, setSessionInfo] = useState(null);
  
  const wsRef = useRef(null);
  const reconnectTimeoutRef = useRef(null);
  
  const connect = useCallback(() => {
    return new Promise((resolve, reject) => {
      try {
        // Clean up existing connection
        if (wsRef.current) {
          wsRef.current.close();
        }
        
        wsRef.current = new WebSocket(WS_URL);
        wsRef.current.binaryType = 'arraybuffer';
        
        wsRef.current.onopen = () => {
          setIsConnected(true);
          setError(null);
          resolve(true);
        };
        
        wsRef.current.onmessage = (event) => {
          try {
            const data = JSON.parse(event.data);
            
            switch (data.type) {
              case 'connected':
                setSessionInfo(data);
                break;
              case 'prediction':
                setPrediction({
                  probability: data.probability,
                  smoothedProbability: data.smoothed_probability,
                  label: data.label,
                  confidence: data.confidence,
                  latency: data.latency_ms,
                  chunkNumber: data.chunk_number,
                  timestamp: data.timestamp,
                });
                break;
              case 'session_summary':
                setSessionInfo(prev => ({ ...prev, summary: data }));
                break;
              case 'error':
                setError(data.message);
                break;
              case 'heartbeat':
                // Connection is alive
                break;
              default:
                console.log('Unknown message type:', data.type);
            }
          } catch (err) {
            console.error('Failed to parse WebSocket message:', err);
          }
        };
        
        wsRef.current.onerror = (err) => {
          setError('WebSocket connection error');
          reject(err);
        };
        
        wsRef.current.onclose = () => {
          setIsConnected(false);
        };
        
      } catch (err) {
        reject(err);
      }
    });
  }, []);
  
  const disconnect = useCallback(() => {
    if (reconnectTimeoutRef.current) {
      clearTimeout(reconnectTimeoutRef.current);
    }
    
    if (wsRef.current) {
      wsRef.current.close();
      wsRef.current = null;
    }
    
    setIsConnected(false);
    setPrediction(null);
  }, []);
  
  const sendAudio = useCallback((audioData) => {
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      // Send as Float32Array buffer
      wsRef.current.send(audioData.buffer.slice(0));
    }
  }, []);
  
  const sendControl = useCallback((message) => {
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify(message));
    }
  }, []);
  
  const reset = useCallback(() => {
    sendControl({ type: 'reset' });
    setPrediction(null);
  }, [sendControl]);
  
  // Cleanup on unmount
  useEffect(() => {
    return () => {
      disconnect();
    };
  }, [disconnect]);
  
  return {
    isConnected,
    prediction,
    error,
    sessionInfo,
    connect,
    disconnect,
    sendAudio,
    sendControl,
    reset,
  };
}

export default useWebSocket;
