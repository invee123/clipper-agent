"""Word-timestamp transcription. Tries mlx-whisper (Apple Silicon GPU) then faster-whisper.
Returns a list of {"start","end","word"} plus the backend name."""
import os

_cache = {}


def _mlx(path, model):
    import mlx_whisper
    r = mlx_whisper.transcribe(path, path_or_hf_repo=model, word_timestamps=True, language="en",
                               condition_on_previous_text=False)
    out = []
    for sg in r.get("segments", []):
        for w in sg.get("words", []) or []:
            if (w.get("word") or "").strip():
                out.append({"start": float(w["start"]), "end": float(w["end"]), "word": w["word"]})
    return out


def _faster(path, model, vad):
    from faster_whisper import WhisperModel
    if model not in _cache:
        _cache[model] = WhisperModel(model, device="cpu", compute_type="int8", cpu_threads=os.cpu_count() or 8)
    segs, _ = _cache[model].transcribe(_load_wav(path), word_timestamps=True, beam_size=5, vad_filter=vad,
                                       condition_on_previous_text=False, language="en")
    return [{"start": x.start, "end": x.end, "word": x.word} for sg in segs for x in sg.words if (x.word or "").strip()]


def _load_wav(path):
    """16 kHz mono PCM wav -> float32 numpy (avoids PyAV decoding)."""
    import wave
    import numpy as np
    wf = wave.open(path)
    a = np.frombuffer(wf.readframes(wf.getnframes()), np.int16).astype(np.float32) / 32768.0
    wf.close()
    return a


def _score(ws):
    return len(set((round(x["start"]), x["word"].strip().lower()) for x in ws))


def transcribe(path, cfg, log=print):
    backend = cfg.get("backend", "auto")
    if backend in ("auto", "mlx"):
        try:
            import mlx_whisper  # noqa
            ws = _mlx(path, cfg.get("mlx_model", "mlx-community/whisper-medium.en-mlx"))
            if ws or backend == "mlx":
                return ws, "mlx"
        except ImportError:
            if backend == "mlx":
                raise
    # faster-whisper: try a few settings and keep the one that covers the most speech (same as the box pipeline)
    best = None
    m = cfg.get("faster_model", "medium.en")
    small = m.replace("medium", "small")
    for name, vad in [(m, True), (m, False), (small, True)]:
        ws = _faster(path, name, vad)
        sc = _score(ws)
        log(f"    faster-whisper {name} vad={vad} words={len(ws)} score={sc}")
        if best is None or sc > best[0] * 1.08:
            best = (sc, ws, f"faster:{name}:vad={vad}")
    return best[1], best[2]
