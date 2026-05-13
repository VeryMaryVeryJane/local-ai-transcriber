import os
import argparse
import gc
import torch
import whisperx
from pathlib import Path
from dotenv import load_dotenv

# Load variables from the .env file securely
load_dotenv()
hf_token = os.getenv("HF_TOKEN")

def transcribe_with_speakers(input_file, output_txt, token):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    batch_size = 16 # Reduce if you run out of memory
    compute_type = "int8" # Change to "float16" if using a modern GPU

    # 1. Transcribe with WhisperX
    print("Loading transcription model...")
    model = whisperx.load_model("medium", device, compute_type=compute_type)
    
    print(f"Transcribing audio from {input_file}...")
    audio = whisperx.load_audio(input_file)
    result = model.transcribe(audio, batch_size=batch_size)

    # 2. Align timestamps (Necessary for accurate speaker matching)
    print("Aligning timestamps...")
    model_a, metadata = whisperx.load_align_model(language_code=result["language"], device=device)
    result = whisperx.align(result["segments"], model_a, metadata, audio, device, return_char_alignments=False)

    # 3. Perform Speaker Diarization
    print("Identifying speakers...")
    os.environ["HF_TOKEN"] = token

    # Define the device explicitly for PyAnnote
    device_string = "cuda" if torch.cuda.is_available() else "cpu"
    torch_device_obj = torch.device(device_string)

    diarize_model = whisperx.diarize.DiarizationPipeline(
        device=torch_device_obj,
        model_name="pyannote/speaker-diarization-3.1"
    )

    diarize_segments = diarize_model(audio)

    # 4. Assign speakers to the transcribed segments
    print("Merging text and speakers...")
    result = whisperx.assign_word_speakers(diarize_segments, result)

    # 5. Export to TXT
    print(f"Saving to {output_txt}...")
    with open(output_txt, "w", encoding="utf-8") as f:
        for segment in result["segments"]:
            speaker = segment.get("speaker", "UNKNOWN")
            start = f"{segment['start']:.2f}s"
            text = segment["text"].strip()
            
            line = f"[{start}] {speaker}: {text}\n"
            f.write(line)
            print(line, end="")

    # Cleanup memory
    gc.collect()
    torch.cuda.empty_cache() if torch.cuda.is_available() else None


if __name__ == "__main__":
    # 1. Set up the Argument Parser for the CLI
    parser = argparse.ArgumentParser(description="AI Transcription & Speaker Diarization Tool")
    parser.add_argument("-i", "--input", required=True, help="Path to the MP4 or audio file")
    
    # 2. Read the commands typed in the terminal
    args = parser.parse_args()

    # 3. Security Check: Ensure the .env file loaded the token
    if not hf_token:
        print("Error: HF_TOKEN not found. Please check your .env file.")
        exit()

    # 4. Process the file paths dynamically based on user input
    video_path = Path(args.input)
    output_path = video_path.with_suffix(".txt")

    # 5. Execute the transcription
    if video_path.exists():
        print(f"\n--- Starting Job: {video_path.name} ---")
        transcribe_with_speakers(str(video_path), str(output_path), hf_token)
        print("\n--- Job Complete! ---")
    else:
        print(f"Error: The system could not find the file at {video_path}")