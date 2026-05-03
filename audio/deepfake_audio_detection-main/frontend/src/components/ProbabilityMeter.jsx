/**
 * Probability Meter Component
 * ===========================
 * 
 * Displays the deepfake detection probability with a visual gauge.
 */

import React from 'react';

function ProbabilityMeter({ probability = 0.5, label = 'UNKNOWN', confidence = 0 }) {
  // Determine color based on probability
  const getColor = () => {
    if (probability < 0.3) return { bg: 'bg-green-500', text: 'text-green-400', ring: 'ring-green-500/50' };
    if (probability < 0.5) return { bg: 'bg-green-400', text: 'text-green-300', ring: 'ring-green-400/50' };
    if (probability < 0.6) return { bg: 'bg-yellow-500', text: 'text-yellow-400', ring: 'ring-yellow-500/50' };
    if (probability < 0.75) return { bg: 'bg-orange-500', text: 'text-orange-400', ring: 'ring-orange-500/50' };
    return { bg: 'bg-red-500', text: 'text-red-400', ring: 'ring-red-500/50' };
  };
  
  const colors = getColor();
  const percentage = Math.round(probability * 100);
  const circumference = 2 * Math.PI * 90; // radius = 90
  const strokeDashoffset = circumference - (probability * circumference);
  
  return (
    <div className="flex flex-col items-center">
      {/* Main gauge */}
      <div className="relative w-56 h-56">
        {/* Background ring */}
        <svg className="w-full h-full transform -rotate-90">
          <circle
            cx="112"
            cy="112"
            r="90"
            fill="none"
            stroke="currentColor"
            strokeWidth="12"
            className="text-gray-700"
          />
          {/* Progress ring */}
          <circle
            cx="112"
            cy="112"
            r="90"
            fill="none"
            stroke="currentColor"
            strokeWidth="12"
            strokeLinecap="round"
            className={colors.text}
            strokeDasharray={circumference}
            strokeDashoffset={strokeDashoffset}
            style={{ transition: 'stroke-dashoffset 0.3s ease-out' }}
          />
        </svg>
        
        {/* Center content */}
        <div className="absolute inset-0 flex flex-col items-center justify-center">
          <span className={`text-5xl font-bold ${colors.text}`}>
            {percentage}%
          </span>
          <span className="text-sm text-gray-400 mt-1">
            Fake Probability
          </span>
        </div>
      </div>
      
      {/* Label */}
      <div className={`mt-4 px-6 py-2 rounded-full ${colors.bg} text-white font-semibold text-lg`}>
        {label}
      </div>
      
      {/* Confidence bar */}
      <div className="mt-4 w-full max-w-xs">
        <div className="flex justify-between text-sm text-gray-400 mb-1">
          <span>Confidence</span>
          <span>{Math.round(confidence * 100)}%</span>
        </div>
        <div className="h-2 bg-gray-700 rounded-full overflow-hidden">
          <div
            className={`h-full ${colors.bg} transition-all duration-300`}
            style={{ width: `${confidence * 100}%` }}
          />
        </div>
      </div>
    </div>
  );
}

export default ProbabilityMeter;
