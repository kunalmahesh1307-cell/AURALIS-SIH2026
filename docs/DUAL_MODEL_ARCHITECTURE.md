# AURALIS Dual-Model Enhancement Architecture

## Model roles
- **DFN2** is the primary model and retains the existing 48 kHz DeepFilterNet2 path.
- **GTCRN** is the independent lightweight backup model. The official reference implementation runs at 16 kHz mono with a 512-point STFT and 256-sample hop.
- The router accepts mono float32 audio at the caller's sample rate, resamples to the selected model's native rate, invokes it, and restores the original sample rate and sample count.

## Runtime assets
The GTCRN architecture is vendored from the official MIT-licensed upstream repository:
https://github.com/Xiaobin-Rong/gtcrn

The pretrained checkpoint is deliberately not committed. Obtain the DNS3 checkpoint `checkpoints/model_trained_on_dns3.tar` from the upstream repository and pass its path to `GTCRNBackend`. Keep the checkpoint under the local models/cache directory and do not commit model binaries without checking size and redistribution terms.

Install optional dependencies in the existing compatible environment:
```powershell
pip install -r requirements-gtcrn.txt
```

## Python API
Construct a `GTCRNBackend(checkpoint_path)` and a DFN2 backend exposing the same `enhance(samples, sample_rate)` method and `sample_rate` property. Pass both to `DualModelEnhancer(dfn2_backend, gtcrn_backend)`.

```python
result = enhancer.enhance(audio, 48000, model="dfn2", fallback=True)
# result.audio, result.requested_model, result.used_model, result.fallback_used
```

Fallback is triggered only by a model/runtime failure. It is not a quality-based automatic selector. Quality-based routing must wait until matched AURALIS validation data establishes a defensible threshold.

## Validation gates
- Unit tests use fake backends and do not prove pretrained model inference.
- Before calling GTCRN integrated, load the real upstream checkpoint and run a real WAV through it.
- Run both models on identical 90 AURALIS mixtures and report PESQ, STOI, SNR/SI-SDR, processing time and RTF separately by noise class and SNR.
- Validate resampling and output-length alignment, then validate causal streaming separately.
- Do not treat upstream paper metrics or upstream CPU RTF as AURALIS measurements.
