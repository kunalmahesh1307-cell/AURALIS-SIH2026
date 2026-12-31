# Model Documentation

AURALIS uses DeepFilterNet2 as its primary speech-enhancement engine and GTCRN as an independent lightweight backup.

Key configuration used in the validated benchmark:
- Sample rate: 48 kHz
- FFT size: 960
- Hop: 480 samples (10 ms)
- ERB bands: 32
- DF bins: 96
- DF order: 5
- DF lookahead: 2
- Model parameters: approximately 2.31 M

The repository should document the exact model source/version and its license/attribution before redistribution of model artifacts.


## GTCRN backup
- Official architecture: https://github.com/Xiaobin-Rong/gtcrn
- License: MIT; see `src/models/GTCRN_LICENSE.txt`.
- Native input: mono 16 kHz float32.
- STFT: n_fft=512, hop=256, sqrt-Hann window.
- External DNS3 checkpoint: `models/checkpoints/model_trained_on_dns3.tar` (not committed).
- Optional dependencies: `requirements-gtcrn.txt`.
- GTCRN is not considered validated until a real checkpoint inference and AURALIS matched-set evaluation are run.
