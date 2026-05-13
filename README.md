# Local AI Transcription & Speaker Diarization CLI

A privacy-first, high-performance transcription tool that runs entirely locally. This project leverages **WhisperX** to provide speaker-labeled transcripts from video and audio files without sending data to the cloud.

## 🚀 The Tech Stack
* **Transcription:** OpenAI Whisper (via Faster-Whisper)
* **Phoneme Alignment:** Wav2Vec2
* **Diarization:** Pyannote Audio 3.1
* **Engine:** Python 3.13 + PyTorch

## 🛠️ Technical Problem Solving (A+ / Tech+ Context)
During development, I optimized this pipeline for **Intel 12th Gen U-Series** architecture, focusing on:
* **System Dependency Management:** Integrated and configured **FFmpeg** for high-efficiency audio stream extraction.
* **Resource Optimization:** Configured `int8` quantization to maximize performance on 40GB RAM systems without a dedicated GPU.
* **Environment Security:** Implemented `python-dotenv` for secure handling of Hugging Face API tokens.

## 📦 Installation & Setup

1. **Prerequisites:** 
   - Ensure [FFmpeg](https://ffmpeg.org/) is installed and added to your System PATH.
   - A [Hugging Face](https://huggingface.co/) account with access granted to `pyannote/speaker-diarization-3.1`.

2. **Clone and Install:**
   ```bash
   pip install -r requirements.txt