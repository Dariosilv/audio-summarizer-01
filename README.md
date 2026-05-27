# Audio Summarizer: Whisper + Ollama

## Descrição do Projeto

Este projeto implementa um pipeline de processamento de áudio que combina duas tecnologias de ponta em IA:
1. **Whisper (OpenAI)**: Para transcrição automática de fala em texto (ASR).
2. **Ollama**: Para processamento de linguagem natural local, extraindo pontos-chave e resumindo o conteúdo transcrito.

O objetivo é fornecer uma ferramenta simples e eficiente para converter reuniões, palestras ou anotações de voz em resumos estruturados e acionáveis, mantendo a privacidade dos dados ao usar modelos locais via Ollama.

## Pré-requisitos

- Python 3.8 ou superior
- [Ollama](https://ollama.com/) instalado e em execução na sua máquina
- Um modelo LLM baixado no Ollama (ex: `llama3`, `mistral`)
- FFmpeg (necessário para o Whisper processar formatos como MP3)

## Instalação

1. Clone este repositório:
   ```bash
   git clone <url-do-seu-repositorio>
   cd audio-summarizer