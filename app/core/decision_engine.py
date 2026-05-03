"""
Decision Engine Module
======================

Handles prediction aggregation, smoothing, and final decision making
for streaming deepfake detection.

This module provides:
- Temporal smoothing of predictions
- Confidence calibration
- Hysteresis for stable predictions
- Multi-chunk aggregation

Design Philosophy:
-----------------
Raw model outputs can be noisy, especially on chunk boundaries.
The decision engine applies post-processing to provide stable,
reliable predictions for real-world applications.
"""

import numpy as np
from typing import Dict, Any, List, Optional, Tuple
from collections import deque
from enum import Enum
import time
import logging

from ..config import settings

logger = logging.getLogger(__name__)


class PredictionState(Enum):
    """Possible prediction states."""
    REAL = "REAL"
    FAKE = "FAKE"
    UNCERTAIN = "UNCERTAIN"


class DecisionEngine:
    """
    Aggregates predictions and makes final decisions.
    
    Features:
    ---------
    1. Exponential Moving Average (EMA) smoothing
    2. Hysteresis to prevent rapid switching
    3. Confidence-based uncertainty detection
    4. Multi-chunk voting for robustness
    
    Usage:
    ------
    ```python
    engine = DecisionEngine()
    
    # Process streaming predictions
    for chunk_probability in predictions:
        decision = engine.process(chunk_probability)
        print(f"Decision: {decision['state']} ({decision['confidence']:.2f})")
    
    # Get session summary
    summary = engine.get_summary()
    ```
    
    Why Smoothing?
    -------------
    - Individual chunk predictions can be noisy
    - Artifacts may be localized (one chunk fake, others real)
    - Humans expect stable predictions, not flickering
    - EMA balances responsiveness with stability
    
    Why Hysteresis?
    --------------
    - Prevents rapid switching around threshold
    - Example: probs = [0.49, 0.51, 0.49, 0.51] would cause flickering
    - With hysteresis: stays at current state until strong evidence
    """
    
    def __init__(
        self,
        threshold: float = None,
        smoothing_alpha: float = None,
        hysteresis_margin: float = 0.1,
        min_confidence: float = None,
        history_size: int = 20
    ):
        """
        Initialize DecisionEngine.
        
        Args:
            threshold: Base classification threshold (default 0.5)
            smoothing_alpha: EMA smoothing factor (0-1, higher = more responsive)
            hysteresis_margin: Margin for state switching
            min_confidence: Minimum confidence to report prediction
            history_size: Number of predictions to keep in history
        """
        self.threshold = threshold or settings.model.DETECTION_THRESHOLD
        self.smoothing_alpha = smoothing_alpha or settings.inference.SMOOTHING_ALPHA
        self.hysteresis_margin = hysteresis_margin
        self.min_confidence = min_confidence or settings.inference.MIN_CONFIDENCE
        
        # State
        self._smoothed_prob = 0.5
        self._current_state = PredictionState.UNCERTAIN
        self._history: deque = deque(maxlen=history_size)
        self._raw_history: deque = deque(maxlen=history_size)
        
        # Tracking
        self._start_time = time.time()
        self._prediction_count = 0
        self._state_changes = 0
        
        logger.debug(
            f"DecisionEngine initialized: "
            f"threshold={self.threshold}, alpha={self.smoothing_alpha}"
        )
    
    def process(
        self,
        probability: float,
        timestamp: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        Process a new prediction and return decision.
        
        Args:
            probability: Raw fake probability [0, 1]
            timestamp: Optional timestamp for the prediction
            
        Returns:
            Decision dictionary with:
                - state: PredictionState (REAL/FAKE/UNCERTAIN)
                - label: String label
                - probability: Raw probability
                - smoothed_probability: EMA-smoothed probability
                - confidence: Confidence score [0, 1]
                - threshold: Current effective threshold
        """
        timestamp = timestamp or time.time()
        
        # Store raw probability
        self._raw_history.append(probability)
        
        # Apply EMA smoothing
        self._smoothed_prob = (
            self.smoothing_alpha * probability + 
            (1 - self.smoothing_alpha) * self._smoothed_prob
        )
        
        # Calculate confidence
        confidence = self._calculate_confidence(self._smoothed_prob)
        
        # Determine state with hysteresis
        new_state = self._determine_state(self._smoothed_prob, confidence)
        
        # Track state changes
        if new_state != self._current_state:
            self._state_changes += 1
            logger.debug(f"State change: {self._current_state} → {new_state}")
        
        self._current_state = new_state
        self._prediction_count += 1
        
        # Build result
        result = {
            'state': new_state,
            'label': new_state.value,
            'probability': probability,
            'smoothed_probability': self._smoothed_prob,
            'confidence': confidence,
            'threshold': self.threshold,
            'prediction_number': self._prediction_count,
            'timestamp': timestamp
        }
        
        # Store in history
        self._history.append(result)
        
        return result
    
    def _calculate_confidence(self, probability: float) -> float:
        """
        Calculate confidence score from probability.
        
        Confidence is highest when probability is close to 0 or 1,
        and lowest when close to 0.5 (uncertain).
        
        Formula: confidence = 2 * |probability - 0.5|
        
        Args:
            probability: Smoothed probability
            
        Returns:
            Confidence score [0, 1]
        """
        return 2 * abs(probability - 0.5)
    
    def _determine_state(
        self,
        probability: float,
        confidence: float
    ) -> PredictionState:
        """
        Determine prediction state with hysteresis.
        
        Hysteresis prevents rapid switching around the threshold.
        To switch state, the probability must exceed threshold ± margin.
        
        Args:
            probability: Smoothed probability
            confidence: Confidence score
            
        Returns:
            New prediction state
        """
        # Check confidence threshold
        if confidence < self.min_confidence:
            return PredictionState.UNCERTAIN
        
        # Hysteresis thresholds
        upper_threshold = self.threshold + self.hysteresis_margin / 2
        lower_threshold = self.threshold - self.hysteresis_margin / 2
        
        if self._current_state == PredictionState.REAL:
            # Need to exceed upper threshold to switch to FAKE
            if probability > upper_threshold:
                return PredictionState.FAKE
            else:
                return PredictionState.REAL
                
        elif self._current_state == PredictionState.FAKE:
            # Need to go below lower threshold to switch to REAL
            if probability < lower_threshold:
                return PredictionState.REAL
            else:
                return PredictionState.FAKE
                
        else:  # UNCERTAIN
            # Use standard threshold for initial decision
            if probability > self.threshold:
                return PredictionState.FAKE
            else:
                return PredictionState.REAL
    
    def get_majority_vote(
        self,
        window_size: int = 5
    ) -> Tuple[PredictionState, float]:
        """
        Get majority vote over recent predictions.
        
        Useful for more robust decisions over multiple chunks.
        
        Args:
            window_size: Number of recent predictions to consider
            
        Returns:
            Tuple of (majority_state, vote_ratio)
        """
        if len(self._history) < window_size:
            recent = list(self._history)
        else:
            recent = list(self._history)[-window_size:]
        
        if not recent:
            return PredictionState.UNCERTAIN, 0.5
        
        # Count votes
        fake_votes = sum(1 for r in recent if r['state'] == PredictionState.FAKE)
        real_votes = sum(1 for r in recent if r['state'] == PredictionState.REAL)
        total_votes = fake_votes + real_votes
        
        if total_votes == 0:
            return PredictionState.UNCERTAIN, 0.5
        
        fake_ratio = fake_votes / total_votes
        
        if fake_ratio > 0.5:
            return PredictionState.FAKE, fake_ratio
        else:
            return PredictionState.REAL, 1 - fake_ratio
    
    def get_summary(self) -> Dict[str, Any]:
        """
        Get summary of decision session.
        
        Returns:
            Summary dictionary with statistics
        """
        if not self._raw_history:
            return {
                'prediction_count': 0,
                'duration': 0,
                'final_state': PredictionState.UNCERTAIN.value
            }
        
        raw_probs = list(self._raw_history)
        
        return {
            'prediction_count': self._prediction_count,
            'duration': time.time() - self._start_time,
            'final_state': self._current_state.value,
            'final_probability': self._smoothed_prob,
            'avg_probability': np.mean(raw_probs),
            'max_probability': np.max(raw_probs),
            'min_probability': np.min(raw_probs),
            'std_probability': np.std(raw_probs),
            'state_changes': self._state_changes,
            'stability': 1 - (self._state_changes / max(1, self._prediction_count))
        }
    
    def reset(self):
        """Reset engine state for new session."""
        self._smoothed_prob = 0.5
        self._current_state = PredictionState.UNCERTAIN
        self._history.clear()
        self._raw_history.clear()
        self._start_time = time.time()
        self._prediction_count = 0
        self._state_changes = 0
        logger.debug("DecisionEngine reset")
    
    @property
    def current_state(self) -> PredictionState:
        """Current prediction state."""
        return self._current_state
    
    @property
    def smoothed_probability(self) -> float:
        """Current smoothed probability."""
        return self._smoothed_prob
    
    @property
    def history(self) -> List[Dict[str, Any]]:
        """Prediction history."""
        return list(self._history)


class MultiStreamDecisionEngine:
    """
    Manages multiple independent decision streams.
    
    Useful for:
    - Multi-participant calls
    - Multiple audio channels
    - A/B testing different parameters
    """
    
    def __init__(self, default_config: Dict[str, Any] = None):
        self.default_config = default_config or {}
        self._streams: Dict[str, DecisionEngine] = {}
    
    def get_stream(self, stream_id: str) -> DecisionEngine:
        """Get or create a decision stream."""
        if stream_id not in self._streams:
            self._streams[stream_id] = DecisionEngine(**self.default_config)
            logger.debug(f"Created new decision stream: {stream_id}")
        return self._streams[stream_id]
    
    def process(
        self,
        stream_id: str,
        probability: float
    ) -> Dict[str, Any]:
        """Process prediction for a specific stream."""
        engine = self.get_stream(stream_id)
        result = engine.process(probability)
        result['stream_id'] = stream_id
        return result
    
    def get_all_summaries(self) -> Dict[str, Dict[str, Any]]:
        """Get summaries for all streams."""
        return {
            stream_id: engine.get_summary()
            for stream_id, engine in self._streams.items()
        }
    
    def reset_stream(self, stream_id: str):
        """Reset a specific stream."""
        if stream_id in self._streams:
            self._streams[stream_id].reset()
    
    def remove_stream(self, stream_id: str):
        """Remove a stream."""
        if stream_id in self._streams:
            del self._streams[stream_id]
            logger.debug(f"Removed decision stream: {stream_id}")
    
    def reset_all(self):
        """Reset all streams."""
        for engine in self._streams.values():
            engine.reset()
