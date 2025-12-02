import numpy as np
import scipy.signal
import torch
import librosa

class ZeroBAS:
    def __init__(self, sample_rate=44100, speed_of_sound=343.0, head_radius=0.0875):
        """
        Initialize ZeroBAS.
        
        Args:
            sample_rate (int): Audio sample rate.
            speed_of_sound (float): Speed of sound in m/s.
            head_radius (float): Approximate radius of the head in meters.
        """
        self.sr = sample_rate
        self.c = speed_of_sound
        self.r = head_radius

    def geometric_time_warping(self, mono_audio, azimuth, elevation, distance):
        """
        Apply Geometric Time Warping (GTW) to simulate ITD using Woodworth's formula.
        
        Args:
            mono_audio (np.ndarray): Mono audio signal (1D array).
            azimuth (float): Source azimuth in degrees (0 is front, positive is left).
            elevation (float): Source elevation in degrees (currently unused in simple model).
            distance (float): Source distance in meters.
            
        Returns:
            tuple: (left_channel, right_channel)
        """
        # Convert azimuth to radians
        theta = np.deg2rad(azimuth)
        
        # Woodworth's formula for ITD (Interaural Time Difference)
        # Time delay = (r/c) * (theta + sin(theta))
        # This is the delay relative to the center of the head.
        # We need delay for left and right ears relative to the source.
        
        # Simplified approach: Calculate path difference to left and right ears
        # For a source at angle theta (0=front, +90=left):
        # Left ear is at +90 deg, Right ear is at -90 deg.
        
        # Effective angle for left ear: theta - 90 (or similar geometric derivation)
        # Using the standard Woodworth approximation for far-field:
        # Delay = (r/c) * (sin(theta) + theta) is for the shadowed ear vs illuminated ear.
        
        # Let's calculate the delay for each ear relative to the center.
        # If source is to the left (positive theta):
        # Left ear is closer. Right ear is farther.
        
        # Time difference from center to ear:
        # If |theta| < pi/2:
        #   t_near = - (r/c) * sin(|theta|)  (arrives earlier than center)
        #   t_far  = + (r/c) * (|theta|)      (arrives later than center, traveling around head)
        # Wait, Woodworth's formula usually gives the *difference*.
        
        # Let's use a robust implementation:
        # ITD = (r/c) * (sin(theta) + theta) for 0 <= theta <= pi/2
        
        abs_theta = np.abs(theta)
        itd = (self.r / self.c) * (np.sin(abs_theta) + abs_theta)
        
        # Calculate sample delay
        delay_samples = int(itd * self.sr)
        
        # Create silence padding
        padding = np.zeros(delay_samples)
        
        if theta > 0: # Source is Left
            # Left ear hears it first (reference). Right ear is delayed.
            left_channel = np.concatenate([mono_audio, padding])
            right_channel = np.concatenate([padding, mono_audio])
        else: # Source is Right
            # Right ear hears it first. Left ear is delayed.
            left_channel = np.concatenate([padding, mono_audio])
            right_channel = np.concatenate([mono_audio, padding])
            
        # Ensure equal length (trim the longer one's excess padding at the end if needed, 
        # but here we just padded the front, so we should pad the back of the other to match)
        # Actually, the above concatenation makes them equal length if we pad the *end* of the early channel.
        
        target_len = len(mono_audio) + delay_samples
        
        if theta > 0:
            left_channel = np.pad(left_channel, (0, delay_samples), 'constant')[:target_len] # This logic is slightly off, let's fix.
            # Correct logic:
            # L: [audio]
            # R: [pad, audio]
            # Result L needs to be length of R.
            left_channel = np.concatenate([mono_audio, padding])
            # right_channel is already [padding, mono_audio]
        else:
            # L: [pad, audio]
            # R: [audio]
            right_channel = np.concatenate([mono_audio, padding])
            
        return left_channel, right_channel

    def amplitude_scaling(self, audio_channel, distance, ref_distance=1.0):
        """
        Apply Amplitude Scaling (AS) to simulate distance attenuation.
        
        Args:
            audio_channel (np.ndarray): Audio signal.
            distance (float): Source distance in meters.
            ref_distance (float): Reference distance where gain is 1.0.
            
        Returns:
            np.ndarray: Scaled audio.
        """
        # Inverse distance law: Amplitude ~ 1/r
        # Avoid division by zero
        dist = max(distance, 0.1)
        gain = ref_distance / dist
        return audio_channel * gain

    def process(self, mono_audio, azimuth, elevation, distance):
        """
        Full pipeline processing.
        """
        # 1. GTW
        left, right = self.geometric_time_warping(mono_audio, azimuth, elevation, distance)
        
        # 2. AS
        left = self.amplitude_scaling(left, distance)
        right = self.amplitude_scaling(right, distance)
        
        # 3. Vocoder (Optional/Future)
        # For now, return the DSP processed signal
        
        # Stack to stereo
        stereo_audio = np.vstack([left, right])
        return stereo_audio
