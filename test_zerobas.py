import numpy as np
import soundfile as sf
from zerobas import ZeroBAS

def create_sine_wave(freq, duration, sr=44100):
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    return 0.5 * np.sin(2 * np.pi * freq * t)

def test_pipeline():
    # 1. Setup
    zerobas = ZeroBAS()
    sr = 44100
    
    # 2. Create dummy audio (1 second sine wave at 440Hz)
    mono_audio = create_sine_wave(440, 1.0, sr)
    
    # 3. Define position (Source at 45 degrees left, 2 meters away)
    azimuth = 45.0
    elevation = 0.0
    distance = 2.0
    
    # 4. Process
    print(f"Processing audio: Azimuth={azimuth}, Distance={distance}")
    stereo_audio = zerobas.process(mono_audio, azimuth, elevation, distance)
    
    # 5. Check output
    print(f"Input shape: {mono_audio.shape}")
    print(f"Output shape: {stereo_audio.shape}")
    
    assert stereo_audio.shape[0] == 2, "Output should be stereo (2 channels)"
    assert stereo_audio.shape[1] >= mono_audio.shape[0], "Output should be at least as long as input"
    
    # 6. Save output
    output_filename = "output_test.wav"
    sf.write(output_filename, stereo_audio.T, sr)
    print(f"Saved test output to {output_filename}")

if __name__ == "__main__":
    test_pipeline()
