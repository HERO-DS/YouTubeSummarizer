# 🤖 YouTube AI Video Summarizer

A machine learning web application built with Python and Gradio that extracts English transcripts from YouTube videos and uses the **DistilBART** language model to generate concise text summaries.

---

## 🚀 Features

* **Dual-Tab Interface:** Summarize directly by pasting a YouTube link or by pasting a raw block of text.
* **Local Hardware Acceleration:** Automatically detects and utilizes NVIDIA CUDA GPUs if available for faster AI inference.
* **Pre-trained AI Pipeline:** Leverages Hugging Face's `sshleifer/distilbart-cnn-12-6` model fine-tuned on the CNN/DailyMail dataset.

---

## 🛠️ Local Setup Instructions

1. **Clone or download** this repository to your machine.
2. Open your terminal and navigate to the project directory.
3. Install the required dependencies using pip:
   ```bash
   pip install -r requirements.txt
