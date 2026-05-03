/**
 * File Uploader Component
 * =======================
 * 
 * Allows users to upload audio files for deepfake analysis.
 */

import React, { useState, useRef } from 'react';
import { Upload, FileAudio, X, Loader2, CheckCircle, AlertCircle } from 'lucide-react';
import { analyzeFile } from '../utils/audioUtils';

function FileUploader({ onResult }) {
  const [file, setFile] = useState(null);
  const [isDragging, setIsDragging] = useState(false);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  
  const inputRef = useRef(null);
  
  const handleDragOver = (e) => {
    e.preventDefault();
    setIsDragging(true);
  };
  
  const handleDragLeave = (e) => {
    e.preventDefault();
    setIsDragging(false);
  };
  
  const handleDrop = (e) => {
    e.preventDefault();
    setIsDragging(false);
    
    const droppedFile = e.dataTransfer.files[0];
    if (droppedFile && isAudioFile(droppedFile)) {
      setFile(droppedFile);
      setError(null);
      setResult(null);
    } else {
      setError('Please upload an audio file (WAV, MP3, FLAC, OGG)');
    }
  };
  
  const handleFileSelect = (e) => {
    const selectedFile = e.target.files[0];
    if (selectedFile) {
      setFile(selectedFile);
      setError(null);
      setResult(null);
    }
  };
  
  const isAudioFile = (file) => {
    const audioTypes = ['audio/wav', 'audio/mp3', 'audio/mpeg', 'audio/flac', 'audio/ogg', 'audio/x-wav'];
    return audioTypes.includes(file.type) || 
           /\.(wav|mp3|flac|ogg|m4a)$/i.test(file.name);
  };
  
  const handleAnalyze = async () => {
    if (!file) return;
    
    setIsAnalyzing(true);
    setError(null);
    setResult(null);
    
    try {
      const analysisResult = await analyzeFile(file);
      setResult(analysisResult);
      
      if (onResult) {
        onResult(analysisResult);
      }
    } catch (err) {
      setError(err.message || 'Analysis failed');
    } finally {
      setIsAnalyzing(false);
    }
  };
  
  const handleClear = () => {
    setFile(null);
    setResult(null);
    setError(null);
    if (inputRef.current) {
      inputRef.current.value = '';
    }
  };
  
  const formatDuration = (seconds) => {
    const mins = Math.floor(seconds / 60);
    const secs = Math.floor(seconds % 60);
    return `${mins}:${secs.toString().padStart(2, '0')}`;
  };
  
  return (
    <div className="w-full max-w-lg">
      {/* Drop zone */}
      <div
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onDrop={handleDrop}
        onClick={() => inputRef.current?.click()}
        className={`
          relative p-8 rounded-xl border-2 border-dashed
          transition-all duration-200 cursor-pointer
          ${isDragging 
            ? 'border-blue-500 bg-blue-500/10' 
            : 'border-gray-600 hover:border-gray-500 bg-gray-800/50'
          }
          ${file ? 'border-solid' : ''}
        `}
      >
        <input
          ref={inputRef}
          type="file"
          accept="audio/*"
          onChange={handleFileSelect}
          className="hidden"
        />
        
        {file ? (
          // File selected
          <div className="flex items-center gap-4">
            <div className="p-3 rounded-lg bg-blue-500/20">
              <FileAudio className="w-8 h-8 text-blue-400" />
            </div>
            <div className="flex-1 min-w-0">
              <p className="text-white font-medium truncate">{file.name}</p>
              <p className="text-sm text-gray-400">
                {(file.size / 1024 / 1024).toFixed(2)} MB
              </p>
            </div>
            <button
              onClick={(e) => { e.stopPropagation(); handleClear(); }}
              className="p-2 rounded-lg hover:bg-gray-700 text-gray-400 hover:text-white transition-colors"
            >
              <X className="w-5 h-5" />
            </button>
          </div>
        ) : (
          // Empty state
          <div className="text-center">
            <Upload className="w-12 h-12 text-gray-500 mx-auto mb-4" />
            <p className="text-gray-300 font-medium mb-1">
              Drop an audio file here
            </p>
            <p className="text-sm text-gray-500">
              or click to browse (WAV, MP3, FLAC, OGG)
            </p>
          </div>
        )}
      </div>
      
      {/* Analyze button */}
      {file && !result && (
        <button
          onClick={handleAnalyze}
          disabled={isAnalyzing}
          className="
            w-full mt-4 py-3 px-4 rounded-lg
            bg-blue-600 hover:bg-blue-700
            text-white font-medium
            transition-colors
            disabled:opacity-50 disabled:cursor-not-allowed
            flex items-center justify-center gap-2
          "
        >
          {isAnalyzing ? (
            <>
              <Loader2 className="w-5 h-5 animate-spin" />
              Analyzing...
            </>
          ) : (
            <>
              <FileAudio className="w-5 h-5" />
              Analyze Audio
            </>
          )}
        </button>
      )}
      
      {/* Error */}
      {error && (
        <div className="mt-4 p-4 rounded-lg bg-red-500/20 border border-red-500/50 flex items-start gap-3">
          <AlertCircle className="w-5 h-5 text-red-400 flex-shrink-0 mt-0.5" />
          <p className="text-red-400 text-sm">{error}</p>
        </div>
      )}
      
      {/* Result */}
      {result && (
        <div className="mt-4 p-4 rounded-lg bg-gray-800 border border-gray-700">
          <div className="flex items-center gap-3 mb-4">
            <CheckCircle className="w-5 h-5 text-green-400" />
            <span className="text-gray-300 font-medium">Analysis Complete</span>
          </div>
          
          {/* Main result */}
          <div className={`
            p-4 rounded-lg text-center mb-4
            ${result.final_prediction === 'FAKE' 
              ? 'bg-red-500/20 border border-red-500/50' 
              : 'bg-green-500/20 border border-green-500/50'
            }
          `}>
            <p className={`text-2xl font-bold ${
              result.final_prediction === 'FAKE' ? 'text-red-400' : 'text-green-400'
            }`}>
              {result.final_prediction}
            </p>
            <p className="text-gray-400 text-sm mt-1">
              {Math.round(result.final_probability * 100)}% fake probability
            </p>
          </div>
          
          {/* Details */}
          <div className="space-y-2 text-sm">
            <div className="flex justify-between">
              <span className="text-gray-500">Duration</span>
              <span className="text-gray-300">{formatDuration(result.duration_seconds)}</span>
            </div>
            <div className="flex justify-between">
              <span className="text-gray-500">Chunks analyzed</span>
              <span className="text-gray-300">{result.chunk_count}</span>
            </div>
            <div className="flex justify-between">
              <span className="text-gray-500">Processing time</span>
              <span className="text-gray-300">{Math.round(result.processing_time_ms)}ms</span>
            </div>
            <div className="flex justify-between">
              <span className="text-gray-500">Confidence</span>
              <span className="text-gray-300">{Math.round(result.final_confidence * 100)}%</span>
            </div>
          </div>
          
          {/* Analyze another */}
          <button
            onClick={handleClear}
            className="
              w-full mt-4 py-2 px-4 rounded-lg
              border border-gray-600 hover:border-gray-500
              text-gray-400 hover:text-gray-300
              transition-colors
            "
          >
            Analyze Another File
          </button>
        </div>
      )}
    </div>
  );
}

export default FileUploader;
