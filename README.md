# Intelligent Transcript Processing Engine

An **NLP-powered Intelligent Transcript Processing Engine** designed to analyze YouTube auto-generated captions and transform noisy transcripts into structured, meaningful insights.

## Table of Contents

1. [Introduction](#introduction)
2. [Objectives](#objectives)
3. [Motivation](#motivation)
4. [System Architecture](#system-architecture)
5. [Hardware and Environment](#hardware-and-environment)
6. [Datasets](#datasets)
7. [Model Architecture and Training](#model-architecture-and-training)
8. [Task Implementation](#task-implementation)
9. [Data Preprocessing](#data-preprocessing)
10. [Training Procedure](#training-procedure)
11. [Limitations](#limitations)
12. [Future Improvements](#future-improvements)
13. [Conclusion](#conclusion)

---

## Introduction

The **Intelligent Transcript Processing Engine** is a multi-model NLP pipeline that processes YouTube auto-generated captions and converts them into clean, structured, and actionable information.

The system performs tasks such as:

* Transcript cleaning
* Caption accuracy evaluation
* Text summarization
* Religion content detection
* Cultural content identification
* Sentiment analysis

This enables YouTube content to become searchable and analyzable without requiring users to watch the entire video.

## Objectives

The system aims to:

* Fetch and clean raw YouTube auto-generated captions.
* Remove filler words, timestamps, and transcript artifacts.
* Extract important topics, entities, keywords, and sentiment.
* Generate concise summaries from long-form transcripts.
* Make video content searchable, analyzable, and actionable.

## Motivation

YouTube contains hundreds of millions of videos, but much of their information remains difficult to analyze automatically.

YouTube auto-generated captions are often:

* **Noisy** — poor grammar, missing punctuation, and incorrectly recognized words.
* **Long** — hours of speech can result in thousands of words.
* **Underutilized** — important information is buried inside large blocks of text.

This project addresses these problems through automated NLP-based transcript analysis.

---

## System Architecture

The system follows a sequential multi-model pipeline.

| Stage  | Input              | Model / Process        | Output                        |
| ------ | ------------------ | ---------------------- | ----------------------------- |
| Input  | YouTube Video ID   | YouTubeTranscriptApi   | Raw transcript                |
| Task 1 | Transcript + Audio | Faster-Whisper + WER   | Accuracy %, WER, label        |
| Task 2 | Transcript         | Mistral-7B             | 5–7 sentence summary          |
| Task 3 | Transcript         | Fine-tuned XLM-RoBERTa | Religion label + confidence   |
| Task 4 | Transcript         | Fine-tuned XLM-RoBERTa | Cultural category             |
| Task 5 | Transcript         | Twitter-XLM-RoBERTa    | Positive / Negative / Neutral |

The pipeline uses a shared preprocessing layer while maintaining separate models and evaluation criteria for each task.

## Hardware and Environment

* **Platform:** Kaggle Notebooks
* **GPU:** NVIDIA Tesla T4 — 16 GB VRAM
* **Python:** 3.12
* **Frameworks:** PyTorch 2.x, HuggingFace Transformers 4.x
* **Libraries:**

  * `transformers`
  * `torch`
  * `librosa`
  * `datasets`
  * `scikit-learn`
  * `xgboost`
  * `faster-whisper`
  * `youtube-transcript-api`
  * `wikipedia-api`

### GPU Memory Management

Since multiple large models are used on a 16 GB Tesla T4:

* Religion and culture models are fine-tuned sequentially.
* Models are moved to CPU when they are not being used.
* `torch.cuda.empty_cache()` and `gc.collect()` are used to release GPU memory.
* Mistral-7B is loaded using **4-bit NF4 quantization**.
* During religion inference, the model is temporarily moved to GPU and returned to CPU afterward.

---

## Datasets

### 1. Religion Dataset

The primary religion dataset is the **rayyan123z/religion** dataset hosted on Kaggle.

| Attribute    | Value       |
| ------------ | ----------- |
| Total rows   | 35,000      |
| Source       | Reddit      |
| Text column  | `Document`  |
| Label column | `subreddit` |
| Used rows    | ~15,000     |

The dataset contains content from religion-specific Reddit communities.

### 2. Wikipedia Augmentation

The Reddit dataset did not contain sufficient examples for:

* Buddhism
* Sikhism
* Judaism

Therefore, Wikipedia articles were programmatically collected for these classes.

Ten articles were collected for each class, including topics such as:

* Buddhism, Gautama Buddha, Zen, Nirvana
* Sikhism, Guru Nanak, Guru Granth Sahib, Khalsa
* Judaism, Torah, Talmud, Synagogue

The articles were split into sentences and assigned the corresponding religion label.

### 3. DRISHTIKON Dataset

The cultural classification model uses the **DRISHTIKON** dataset.

| Attribute             | Value                              |
| --------------------- | ---------------------------------- |
| Total rows            | 64,290                             |
| Type                  | Multi-language Indian cultural Q&A |
| Input                 | Question + Answer                  |
| Original categories   | 13                                 |
| Final classes         | 11                                 |
| Maximum samples/class | 1,000                              |

The final 11 cultural categories are:

* Art
* Costume
* Cuisine
* Festival
* History
* Language
* Music
* Personalities
* Religion
* Rituals and Ceremonies
* Tourism

---

## Model Architecture and Training

### XLM-RoBERTa

Both the religion and cultural classifiers are built using:

**`xlm-roberta-base`**

The model is a multilingual transformer with:

* 12 transformer layers
* 278 million parameters
* 250,000-token SentencePiece vocabulary
* Support for multilingual and code-switched text

### Model Configuration

| Property              | Religion Model     | Culture Model      |
| --------------------- | ------------------ | ------------------ |
| Base model            | `xlm-roberta-base` | `xlm-roberta-base` |
| Classes               | 7                  | 11                 |
| Max token length      | 256                | 128                |
| Unfrozen layers       | 9–11 + classifier  | 8–11 + classifier  |
| Learning rate         | `1e-5`             | `2e-5`             |
| Epochs                | 8                  | 4                  |
| Batch size            | 8                  | 8                  |
| Gradient accumulation | 2                  | 2                  |
| Weight decay          | 0.05               | 0.01               |
| Class weighting       | Balanced           | Balanced           |

### Partial Layer Freezing

Instead of fine-tuning all 278 million parameters, only the upper transformer layers and classification head are trained.

* **Religion:** Layers 9, 10, 11 + classifier
* **Culture:** Layers 8, 9, 10, 11 + classifier

Gradient accumulation is used to achieve an effective batch size of 16 without requiring additional GPU memory.

---

## Task Implementation

### Task 1 — Caption Accuracy Evaluation

YouTube auto-generated captions are compared against an independent transcription generated using **Faster-Whisper**.

#### Process

1. Download the first 120 seconds of video audio using `yt-dlp`.
2. Convert/download the audio as MP3.
3. Generate a reference transcription using Faster-Whisper Tiny.
4. Clean both transcripts.
5. Calculate Word Error Rate (WER) using `jiwer`.
6. Convert WER into an accuracy score.

**Formula:**

```text
WER = (Substitutions + Deletions + Insertions) / Reference Words

Accuracy = max(0, 1 - WER) × 100
```

| Accuracy | Label              |
| -------- | ------------------ |
| 70–100%  | Accurate           |
| 40–69%   | Partially Accurate |
| 0–39%    | Inaccurate         |

---

### Task 2 — Transcript Summarization

Long transcripts are summarized using:

**Mistral-7B-Instruct-v0.1**

The model is loaded using **4-bit NF4 quantization**.

#### Process

* Clean the transcript.
* Extract the first 600 words.
* Generate a 5–7 sentence summary.
* Use a low temperature of `0.3` for concise and factual output.

Generation parameters:

```text
max_new_tokens = 120
temperature = 0.3
top_p = 0.9
repetition_penalty = 1.1
do_sample = True
```

---

### Task 3 — Religion Content Detection

The fine-tuned XLM-RoBERTa model classifies transcript content into **7 religion-related classes**.

Classes:

1. Buddhism
2. Christianity
3. Hinduism
4. Islam
5. Judaism
6. Other
7. Sikhism

#### Inference Process

1. Clean the transcript.
2. Extract the first 1,024 characters.
3. Tokenize using a maximum length of 256.
4. Generate logits for all seven classes.
5. Apply softmax to obtain probabilities.
6. Select the class with the highest probability.
7. Return confidence scores for all classes.

If maximum confidence is below **40%**, the output is reported as:

```text
non-religious / mixed
```

---

### Task 4 — Cultural Content Identification

The fine-tuned XLM-RoBERTa culture model identifies the primary cultural category of the transcript.

The system returns:

* Primary cultural category
* Top-3 predicted categories
* Confidence scores

This allows transcripts covering multiple cultural domains to be identified more effectively.

---

### Task 5 — Sentiment Analysis

Sentiment analysis uses:

**`cardiffnlp/twitter-xlm-roberta-base-sentiment`**

The model classifies text as:

* Positive
* Negative
* Neutral

#### Chunking Strategy

Long transcripts are divided into **100-word chunks**, with up to 500 words processed.

Each chunk is classified independently.

The final sentiment is determined using majority voting, while the percentage distribution is also reported.

Example:

```text
80% Negative
20% Neutral
```

This reduces the truncation problem caused by passing a complete long transcript to a transformer model.

---

## Data Preprocessing

### Text Cleaning

A common `clean_text()` function is applied to transcripts.

It performs:

* Removal of bracketed content such as `[Music]` and `[Applause]`
* Removal of unnecessary special characters
* Whitespace normalization
* Conversion to lowercase

For Reddit data, additional preprocessing removes:

* URLs
* Reddit user mentions
* Subreddit links

This prevents the models from learning platform-specific artifacts.

### Label Normalization

The DRISHTIKON dataset contains inconsistent labels. A label-cleaning function normalizes these variations.

Examples:

| Raw Label                       | Normalized           |
| ------------------------------- | -------------------- |
| Cuisine, Cousinie               | `cuisine`            |
| language, languages             | `language`           |
| festivals, Festival             | `festival`           |
| Dance and Music                 | `music`              |
| Costumes, Clothing              | `costume`            |
| Rituals, Rituals and Ceremonies | `rituals_ceremonies` |

### Class Balancing

To reduce class imbalance:

* Religion dataset: maximum 2,000 samples per class.
* Culture dataset: maximum 1,000 samples per class.
* Balanced class weights are calculated using `compute_class_weight()`.

The final culture training dataset contains approximately **9,350 samples across 11 classes**.

---

## Training Procedure

### Custom Dataset

A custom `TextClassDataset` handles tokenization during training.

Each sample contains:

```text
input_ids
attention_mask
labels
```

Padding is performed using `max_length`.

### Weighted Loss

A custom `WeightedTrainer` extends HuggingFace's `Trainer`.

It uses weighted cross-entropy loss:

```text
CrossEntropyLoss(weight=class_weights)
```

This gives minority classes greater influence during training.

### Early Stopping

`EarlyStoppingCallback` is used with a patience of **3 epochs**.

* Religion model: best checkpoint selected using `eval_accuracy`.
* Culture model: best checkpoint selected using `eval_loss`.

`load_best_model_at_end=True` ensures that the best-performing checkpoint is used.

### Training Configuration

| Parameter             | Religion | Culture  |
| --------------------- | -------- | -------- |
| Optimizer             | AdamW    | AdamW    |
| Learning rate         | `1e-5`   | `2e-5`   |
| Weight decay          | `0.05`   | `0.01`   |
| Warmup ratio          | `0.1`    | `0.1`    |
| Maximum epochs        | 8        | 4        |
| Batch size            | 8        | 8        |
| Gradient accumulation | 2        | 2        |
| Effective batch size  | 16       | 16       |
| Precision             | FP16     | FP16     |
| Early stopping        | 3 epochs | 3 epochs |

---

## Known Limitations

1. Buddhism, Sikhism, and Judaism are trained using Wikipedia data rather than conversational Reddit data, creating a potential domain mismatch.
2. The cultural model is trained primarily on Indian cultural content and may not generalize well to other cultural domains.
3. Mistral-7B only processes the first 600 words for summarization, which can miss important information from longer videos.
4. Difficult accents, technical vocabulary, or non-English content can negatively affect caption accuracy.
5. The models were trained exclusively on English data and may produce unreliable predictions for non-English transcripts.

---

## Future Improvements

Potential improvements include:

* Collect conversational training data for Buddhism, Sikhism, and Judaism.
* Replace Faster-Whisper Tiny with Medium or Large-v3 for improved transcription accuracy.
* Extend cultural classification to non-Indian cultural domains.
* Use sliding-window inference for long transcripts instead of truncating at the first 1,024 characters.
* Average predictions across multiple transcript windows.

---

## Results

The religion classification model achieved **89.1% validation accuracy** using:

* Reddit-based training data
* Wikipedia augmentation
* XLM-RoBERTa
* Partial layer fine-tuning
* Balanced class weights

Testing on real YouTube videos demonstrated strong confidence for dedicated religious content, including **98%+ confidence** for identified Islam and Hinduism content.

---

## Conclusion

The **Intelligent Transcript Processing Engine** demonstrates how multiple state-of-the-art NLP models can be combined into an end-to-end YouTube transcript analysis pipeline.

The system performs five major analytical tasks:

1. Caption accuracy evaluation
2. Transcript summarization
3. Religion detection
4. Cultural content identification
5. Sentiment analysis

The combination of sequential GPU memory management, weighted loss training, confidence thresholding, partial fine-tuning, and early stopping enables the complete pipeline to run on a single NVIDIA Tesla T4 GPU in a Kaggle environment.

The project provides a practical approach for transforming raw YouTube auto-generated captions into structured and actionable information.
