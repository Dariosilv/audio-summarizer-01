import sys
import os
import argparse
from faster_whisper import WhisperModel
import ollama

class AudioTranscriber:
    """
    Responsável por transcrever áudio para texto usando Faster-Whisper.
    """
    def __init__(self, model_size="small"):
        print(f"Carregando modelo Whisper '{model_size}'...")
        # device="cpu" garante compatibilidade. Use "cuda" se tiver GPU NVIDIA.
        self.model = WhisperModel(model_size, device="cpu", compute_type="int8")
        print("Modelo pronto.")

    def transcribe(self, audio_path: str) -> str:
        if not os.path.exists(audio_path):
            raise FileNotFoundError(f"Arquivo não encontrado: {audio_path}")
        
        print("Transcrevendo áudio...")
        # language="pt" força o português. Remova se quiser detecção automática.
        segments, info = self.model.transcribe(audio_path, language="pt")
        
        transcript = " ".join([segment.text for segment in segments])
        
        if not transcript.strip():
            print("Aviso: Nenhuma fala detectada no áudio.")
            
        return transcript.strip()

class KeyPointExtractor:
    """
    Responsável por resumir textos usando Ollama (LLM local).
    """
    def __init__(self, model_name="llama3"):
        self.model_name = model_name
        try:
            ollama.list() # Verifica conexão
        except Exception:
            raise ConnectionError("Ollama não está rodando. Inicie o aplicativo Ollama.")

    def extract_key_points(self, text: str) -> str:
        if not text:
            return "Não há texto para resumir."

        prompt = f"""
        Atue como um assistente executivo. Analise a transcrição abaixo e extraia os pontos-chave.
        Formate a resposta como uma lista de tópicos (bullet points). Seja conciso.

        Transcrição:
        "{text}"
        """
        
        response = ollama.chat(model=self.model_name, messages=[
            {'role': 'user', 'content': prompt},
        ])
        return response['message']['content']

def main():
    parser = argparse.ArgumentParser(description="Pipeline de Áudio para Resumo com IA")
    parser.add_argument("--audio", type=str, required=True, help="Caminho do arquivo de áudio (.mp3 ou .wav)")
    parser.add_argument("--whisper-model", type=str, default="small", choices=["tiny", "base", "small", "medium"], help="Tamanho do modelo Whisper")
    parser.add_argument("--ollama-model", type=str, default="llama3", help="Modelo LLM do Ollama")
    
    args = parser.parse_args()

    try:
        # Passo 1: Transcrição
        transcriber = AudioTranscriber(model_size=args.whisper_model)
        transcript = transcriber.transcribe(args.audio)
        
        print("\n--- Transcrição Completa ---")
        print(transcript)
        
        # Passo 2: Resumo
        extractor = KeyPointExtractor(model_name=args.ollama_model)
        print("\nGerando resumo com IA...")
        summary = extractor.extract_key_points(transcript)
        
        print("\n--- Pontos-Chave ---")
        print(summary)
        
    except Exception as e:
        print(f"\nErro durante a execução: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
    