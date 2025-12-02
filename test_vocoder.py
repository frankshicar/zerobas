import numpy as np
import soundfile as sf
from zerobas import ZeroBAS
import time

def create_complex_tone(duration, sr=44100):
    """Creates a more complex sound (sawtooth-like) to better hear vocoder effects."""
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    # Fundamental + Harmonics
    signal = 0.5 * np.sin(2 * np.pi * 220 * t)
    signal += 0.3 * np.sin(2 * np.pi * 440 * t)
    signal += 0.2 * np.sin(2 * np.pi * 660 * t)
    return signal

def test_vocoder_modes():
    print("Testing ZeroBAS with HiFi-GAN Vocoder...")
    zerobas = ZeroBAS()
    sr = 44100
    duration = 3.0
    
    # Create source audio
    mono_audio = create_complex_tone(duration, sr)
    
    # Position: Left 45 degrees, 2 meters
    azimuth = 45.0
    elevation = 0.0
    distance = 2.0
    
    # 1. Mode: NO Vocoder (Baseline)
    print("\n--- Generating Baseline (No Vocoder) ---")
    start = time.time()
    stereo_base = zerobas.process(mono_audio, azimuth, elevation, distance, use_vocoder=False)
    print(f"Done in {time.time() - start:.2f}s")
    sf.write('output_baseline.wav', stereo_base.T, sr)
    
    # 2. Mode: PRE-Spatialization Vocoder
    # (Vocoder cleans up mono -> GTW spatializes it)
    print("\n--- Generating Pre-Spatialization Vocoder ---")
    print("Downloading/Loading model might take time on first run...")
    start = time.time()
    stereo_pre = zerobas.process(mono_audio, azimuth, elevation, distance, use_vocoder=True, vocoder_stage='pre')
    print(f"Done in {time.time() - start:.2f}s")
    sf.write('output_vocoder_pre.wav', stereo_pre.T, sr)
    
    # 3. Mode: POST-Spatialization Vocoder
    # (GTW spatializes -> Vocoder reconstructs L/R separately)
    # This is risky for phase, but let's test it.
    print("\n--- Generating Post-Spatialization Vocoder ---")
    start = time.time()
    stereo_post = zerobas.process(mono_audio, azimuth, elevation, distance, use_vocoder=True, vocoder_stage='post')
    print(f"Done in {time.time() - start:.2f}s")
    sf.write('output_vocoder_post.wav', stereo_post.T, sr)
    
    print("\nTest Complete!")
    print("1. output_baseline.wav: DSP only")
    print("2. output_vocoder_pre.wav: HiFi-GAN -> DSP (Recommended)")
    print("3. output_vocoder_post.wav: DSP -> HiFi-GAN (Experimental)")

if __name__ == "__main__":
    test_vocoder_modes()
