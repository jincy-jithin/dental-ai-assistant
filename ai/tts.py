from gtts import gTTS

def speak(text):
   
   file = "response.mp3"
   tts = gTTS(text)
   tts.save(file)
   return file