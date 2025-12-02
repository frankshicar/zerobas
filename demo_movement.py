import numpy as np
import soundfile as sf
from zerobas import ZeroBAS

def create_pulsed_tone(freq, duration, sr=44100, pulse_rate=4):
    """Creates a pulsed sine wave (beep-beep-beep)."""
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    sine = 0.5 * np.sin(2 * np.pi * freq * t)
    
    # Apply amplitude modulation (pulse)
    modulator = 0.5 * (1 + np.sign(np.sin(2 * np.pi * pulse_rate * t)))
    return sine * modulator

def demo_azimuth_sweep():
    print("Generating Azimuth Sweep Demo (Left -> Right)...")
    zerobas = ZeroBAS()
    sr = 44100
    duration = 5.0 # seconds
    
    # Create source audio
    mono_audio = create_pulsed_tone(440, duration, sr)
    
    # Process in chunks to simulate movement
    chunk_size = int(0.1 * sr) # 100ms chunks
    num_chunks = len(mono_audio) // chunk_size
    
    left_channels = []
    right_channels = []
    
    for i in range(num_chunks):
        chunk = mono_audio[i*chunk_size : (i+1)*chunk_size]
        
        # Move from 90 (Left) to -90 (Right)
        # Note: In our code, +90 is Left, -90 is Right (based on standard math, check implementation)
        # Let's check implementation: 
        # if theta > 0 (Left): Left hears first.
        # So +90 is Left.
        
        progress = i / num_chunks
        azimuth = 90 - (180 * progress) # 90 -> -90
        
        l, r = zerobas.geometric_time_warping(chunk, azimuth, 0, 1.0)
        l = zerobas.amplitude_scaling(l, 1.0)
        r = zerobas.amplitude_scaling(r, 1.0)
        
        # GTW changes length, we need to handle overlap-add or just simple concat for demo
        # Simple concat might cause clicks, but good enough for spatial check
        # To make it cleaner, we crop to original chunk size (lossy) or pad.
        # For this simple demo, let's just keep the processed chunks. 
        # But wait, GTW adds delay. If we just concat, the timing will drift.
        # For a proper demo without clicks, we should just process static chunks or use a cross-fade.
        # Let's just use the raw output, it might be slightly longer than input.
        
        left_channels.append(l)
        right_channels.append(r)

    # Concatenate
    full_left = np.concatenate(left_channels)
    full_right = np.concatenate(right_channels)
    
    # Ensure equal length
    min_len = min(len(full_left), len(full_right))
    stereo = np.vstack([full_left[:min_len], full_right[:min_len]])
    
    sf.write('demo_azimuth_sweep.wav', stereo.T, sr)
    print("Saved demo_azimuth_sweep.wav")

def demo_distance_change():
    print("Generating Distance Demo (Near -> Far)...")
    zerobas = ZeroBAS()
    sr = 44100
    duration = 5.0
    
    mono_audio = create_pulsed_tone(880, duration, sr) # Higher pitch
    
    chunk_size = int(0.1 * sr)
    num_chunks = len(mono_audio) // chunk_size
    
    left_channels = []
    right_channels = []
    
    for i in range(num_chunks):
        chunk = mono_audio[i*chunk_size : (i+1)*chunk_size]
        
        progress = i / num_chunks
        distance = 1.0 + (9.0 * progress) # 1m -> 10m
        
        # Keep azimuth at 0 (Center)
        l, r = zerobas.geometric_time_warping(chunk, 0, 0, distance)
        l = zerobas.amplitude_scaling(l, distance)
        r = zerobas.amplitude_scaling(r, distance)
        
        left_channels.append(l)
        right_channels.append(r)

    full_left = np.concatenate(left_channels)
    full_right = np.concatenate(right_channels)
    min_len = min(len(full_left), len(full_right))
    stereo = np.vstack([full_left[:min_len], full_right[:min_len]])
    
    sf.write('demo_distance_sweep.wav', stereo.T, sr)
    print("Saved demo_distance_sweep.wav")

if __name__ == "__main__":
    demo_azimuth_sweep()
    demo_distance_change()
