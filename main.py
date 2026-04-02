from fastapi import FastAPI, UploadFile, File
import numpy as np
import librosa
import tempfile

app = FastAPI()

@app.post("/analyze")
async def analyze(file: UploadFile = File(...)):
    with tempfile.NamedTemporaryFile(delete=False) as tmp:
        tmp.write(await file.read())
        filename = tmp.name

    y, sr = librosa.load(filename)

    rms = librosa.feature.rms(y=y)[0]

    start = np.mean(rms[:len(rms)//5])
    end = np.mean(rms[-len(rms)//5:])
    fatigue = (start - end) / start

    jitter = np.std(rms) / np.mean(rms)

    mg_probability = min(max(fatigue + jitter, 0), 1)

    return {
        "fatigue_index": float(fatigue),
        "jitter": float(jitter),
        "mg_probability": float(mg_probability)
    }
