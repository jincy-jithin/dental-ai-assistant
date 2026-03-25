from faster_whisper import WhisperModel

model = WhisperModel("base")

def transcribe(audio_file):

    segments, _ = model.transcribe(audio_file)
    text = ""

    for seg in segments:
        text += seg.text
    return text.strip()    