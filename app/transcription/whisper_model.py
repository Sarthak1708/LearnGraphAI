from functools import lru_cache

from faster_whisper import WhisperModel


MODEL_SIZE = "base"


@lru_cache(maxsize=1)
def get_whisper_model() -> WhisperModel:

    model = WhisperModel(
        MODEL_SIZE,
        device="cpu",
        compute_type="int8",
        cpu_threads=4,
        num_workers=1
    )

    return model
