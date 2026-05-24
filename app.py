import re
from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api.formatters import TextFormatter
import torch
import gradio as gr
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# 1. Setup the AI Hardware Accelerator
device = "cuda" if torch.cuda.is_available() else "cpu"
model_id = "sshleifer/distilbart-cnn-12-6"

print("Loading AI Model weights... Please hold.")
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForSeq2SeqLM.from_pretrained(
    model_id, 
    torch_dtype=torch.float16 if device == "cuda" else torch.float32
).to(device)


# 2. Extract Video ID from URL
def extract_video_id(url):
    pattern = r'(?:v=|\/v\/|youtu\.be\/|\/embed\/|\/shorts\/|^)([a-zA-Z0-9_-]{11})'
    match = re.search(pattern, url)
    return match.group(1) if match else None


# 3. Get the Transcript
def get_youtube_transcript(video_url):
    video_id = extract_video_id(video_url)
    if not video_id:
        return None  # Return None so our main pipeline knows something went wrong
    
    try:
        ytt_api = YouTubeTranscriptApi()
        raw_transcript = ytt_api.fetch(video_id)
        formatter = TextFormatter()
        return formatter.format_transcript(raw_transcript)
    except Exception as e:
        print(f"Transcript Error: {e}")
        return None


# 4. Core Workflow Pipeline: URL -> Transcript -> AI Summary
def process_youtube_summary(url):
    # Step A: Clean up any hidden whitespace inputs from the browser
    cleaned_url = url.strip()
    
    if not cleaned_url:
        return "Error: Please enter a valid YouTube URL."
        
    # Step B: Fetch the text transcript using our cleaned link
    transcript_text = get_youtube_transcript(cleaned_url)
    
    # Step C: Safety check in case the video has no subtitles
    if not transcript_text:
        attempted_id = extract_video_id(cleaned_url)
        return f"Error: Could not retrieve a transcript. Parsed ID was '{attempted_id}'. Ensure the video has English captions enabled."
        
    # Step D: Convert the text transcript into numbers (tokens) for the AI
    inputs = tokenizer(transcript_text, return_tensors="pt", truncation=True).to(device)
    
    # Step E: Let the model read the text and generate a summary
    with torch.no_grad():
        summary_ids = model.generate(
            inputs["input_ids"], 
            max_new_tokens=150, 
            min_length=30, 
            do_sample=False
        )
        
    # Step F: Translate the AI's numerical tokens back into an English summary
    return tokenizer.decode(summary_ids[0], skip_special_tokens=True)


# 5. Launch the Web Interface Dashboard
if __name__ == "__main__":
    print("Launching your local web server...")
    
    demo = gr.Interface(
        fn=process_youtube_summary,  
        inputs=gr.Textbox(lines=2, placeholder="Paste your YouTube link here (e.g., https://youtu.be/...)"), 
        outputs=gr.Textbox(label="AI-Generated Summary"),
        title="YouTube AI Video Summarizer",
        description="Paste any YouTube video URL with English captions to get a fast, machine-learning-driven textual summary."
    )

    demo.launch()
