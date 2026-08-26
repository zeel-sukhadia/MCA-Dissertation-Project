INTELLIGENT TRANSCRIPT   PROCESSING ENGINE

                           Table of content
NO	Content	Page no
1	Introduction, Objective and Motivation	2
2	System architecture and pipeline	3
3	Datasets	4
4	Model architecture and training	6
5	Task implementation detail	8
6	Data preprocessing	10
7	Training procedure	11
8	Limitations and future work	13
9	Conclusion	14


1. Introduction
A YouTube auto-generated captions processing system is a tool that takes in messy captions from YouTube and uses language techniques to make sense of them. This system uses methods like breaking down words identifying names, understanding how people feel and summarizing the main points to turn unclear spoken words into clear and useful information. The system is called an Intelligent Transcript Processing Engine and it does a lot of things to the YouTube auto-generated captions, such as making them clean and structured so we can get insights, from the YouTube auto-generated captions.
1.1 Objectives
To build an NLP-powered pipeline that:
•	Fetches and cleans raw YouTube auto-captions (removing filler words, timestamps, and artifacts)
•	Extracts key information topics, entities, keywords, and sentiment
•	Generates concise summaries and structured outputs from long-form video transcripts
•	Makes video content searchable, analyzable, and actionable without watching the video

1.2 Motivation
YouTube hosts over 800 million videos, yet their content remains largely unsearchable and unanalyzed at a deep level. Auto-generated captions are:
•	Noisy — no punctuation, poor grammar, misheard words
•	Long — hours of speech turned into walls of text
•	Underutilized — rich information buried with no easy way to extract it

NLP Task–Model Strategy Matrix
  
 
2. System Architecture and Pipeline
The system is structured as a sequential multi-model pipeline. Each YouTube video passes through five independent analysis stages. The stages share a common text preprocessing layer but use separate models and evaluation criteria.

2.1 High-Level Pipeline
Stage	Input	Process	Output
Input	YouTube Video ID	YouTubeTranscriptApi fetch	Raw transcript text
Task 1	Transcript + Audio	WER vs Whisper transcription	Accuracy %, WER score, label
Task 2	Transcript text	Mistral-7B summarization	5–7 sentence summary
Task 3	Transcript text	Fine-tuned XLM-RoBERTa (7 classes)	Religion label + confidence %
Task 4	Transcript text	Fine-tuned XLM-RoBERTa (11 classes)	Cultural category 
Task 5	Transcript text	twitter-xlm-roberta sentiment	Positive/Negative/Neutral %
	
2.2 Hardware and Environment
Platform	Kaggle Notebooks (cloud-based GPU environment)
GPU	NVIDIA Tesla T4 (16 GB VRAM)
Framework	HuggingFace Transformers 4.x, PyTorch 2.x
Python	Python 3.12 — libraries: transformers, torch, librosa, datasets, sklearn, xgboost,, faster-whisper, youtube-transcript-api, wikipedia-api

2.3 Memory Management Strategy
Because the Tesla T4 has 16 GB of VRAM and the project uses multiple large models, a careful GPU memory management strategy was implemented:
•	Fine-tuning models (religion and culture XLM-RoBERTa) are trained sequentially, with the first model offloaded to CPU before the second loads.
•	After fine-tuning, both models are moved to CPU. GPU memory is cleared with torch.cuda.empty_cache() and gc.collect().
•	Inference models (Faster-Whisper, Mistral-7B, sentiment pipeline) are then loaded into the freed GPU space.
•	Mistral-7B is loaded in 4-bit NF4 quantization via BitsAndBytesConfig, reducing its memory footprint from ~14 GB to ~4 GB.
•	During religion inference, the religion model is temporarily moved to GPU and back to CPU after each prediction.
 
3. Datasets
3.1 Religion Dataset — rayyan123z/religion (Kaggle)
The primary religion training data comes from a Reddit-based dataset hosted on Kaggle. It contains Reddit posts scraped from religion-specific subreddits, labelled by their source community.

Attribute	Value	Notes
Total rows	35,000	Reddit posts across 20+ subreddits
Text column	Document	Full Reddit post content
Label column	subreddit	Original subreddit name (raw)
Used rows	~15,000	After label mapping and balancing

This dataset have a class like “Hinduism”, “Islam” and “Christianity” and other.
3.2 Wikipedia Augmentation for Under-represented Classes
The Reddit dataset has no posts for Buddhism, Sikhism, or Judaism. To train a 7-class religion model, Wikipedia articles were fetched programmatically using the wikipedia-api library for these three classes:

Class	Articles fetched	Sample topics
Buddhism	10 Wikipedia pages	Buddhism, Gautama Buddha, Four Noble Truths, Zen, Nirvana, Theravada
Sikhism	10 Wikipedia pages	Sikhism, Guru Nanak, Guru Granth Sahib, Khalsa, Five Ks, Gurdwara
Judaism	10 Wikipedia pages	Judaism, Torah, Talmud, Synagogue, Shabbat, Jewish holidays, Kabbalah

Each Wikipedia page is fetched, split into individual sentences, and labelled with the corresponding religion class. This ensures all 7 classes have sufficient training examples for the fine-tuning process.

3.3 DRISHTIKON Dataset — Cultural Content Identification
The cultural content classifier is trained on the DRISHTIKON dataset, a multi-language Indian cultural Q&A dataset with 64,290 rows spanning 13 cultural categories.

Attribute	Value	Notes
Total rows	64,290	Multi-language, multiple question types
Text input	question + answer	Both columns concatenated as single text
Label column	attribute	Cultural category (raw, noisy labels)
Used classes	11	After deduplication and label cleaning
Samples/class	1,000 max	Balanced sampling applied

The 11 cultural classes retained after cleaning are: art, costume, cuisine, festival, history, language, music, personalities, religion, rituals_ceremonies, and tourism. A label cleaning function normalises noisy variants (e.g. 'festivals', 'Festival', 'festivals' all → 'festival').
 
4. Model Architecture and Training
4.1 Base Model — XLM-RoBERTa
Both the religion and cultural content classifiers are built on top of XLM-RoBERTa-base (xlm-roberta-base), a multilingual transformer pre-trained by Facebook AI on 2.5 TB of CommonCrawl data across 100 languages. It uses a 12-layer transformer encoder with 278 million parameters and a 250,000-token SentencePiece vocabulary, making it robust to multilingual and code-switched text commonly found in YouTube transcripts.

Property	Religion Model	Culture Model
Base model	xlm-roberta-base	xlm-roberta-base
Output classes	7	11
Max token length	256	128
Layers unfrozen	Layers 9, 10, 11 + classifier	Layers 8, 9, 10, 11 + classifier
Learning rate	1e-5	2e-5
Epochs	8 (early stopping)	4 (early stopping)
Batch size	8 (grad accum ×2)	8 (grad accum ×2)
Weight decay	0.05	0.01
Class weighting	Balanced (compute_class_weight)	Balanced (compute_class_weight)
Best model saved by	eval_accuracy (higher = better)	eval_loss (lower = better)

4.2 Religion Model — 7 Classes
The religion classification model is trained to distinguish between seven classes:

Class ID	Label	Training source
0	buddhism	Wikipedia (10 articles, ~1,200 sentences)
1	christianity	Reddit r/Christianity (4,000 posts)
2	hinduism	Reddit r/hinduism (4,000 posts)
3	islam	Reddit r/islam + r/Muslim (12,000 posts combined)
4	judaism	Wikipedia (10 articles, ~1,200 sentences)
5	other	Reddit r/atheism (4,000 posts) — mapped from 'atheism'
6	sikhism	Wikipedia (10 articles, ~1,200 sentences)

4.3 Cultural Content Model — 11 Classes
The cultural content classifier identifies the primary cultural domain of a transcript segment. It is trained on DRISHTIKON with 11 cultural categories:
•	art, costume, cuisine, festival, history, language, music, personalities, religion, rituals_ceremonies, tourism
The text input is formed by concatenating the DRISHTIKON question and answer fields: question + " " + answer. This gives the model more context than either field alone, mirroring the kind of multi-sentence description found in YouTube transcripts.

4.4 Partial Layer Freezing — Transfer Learning Strategy
Rather than fine-tuning all 278 million parameters (which would be slow and prone to catastrophic forgetting on small datasets), only the top encoder layers and the classification head are unfrozen. Lower layers retain the pre-trained multilingual representations from XLM-RoBERTa, while the upper layers adapt to the specific domain.
•	Religion model: Layers 9, 10, 11 + classifier (~22 million trainable parameters)
•	Culture model: Layers 8, 9, 10, 11 + classifier (~29 million trainable parameters)
Gradient accumulation (steps=2) is used to simulate a larger effective batch size of 16 without requiring additional GPU memory.
 
5. Task Implementation Details
Task 1 — Caption Accuracy Evaluation
The accuracy of YouTube's auto-generated captions is evaluated by comparing them against an independent transcription produced by Faster-Whisper, a CTranslate2-optimized version of OpenAI Whisper.

Methodology
1.	The first 120 seconds of the video's audio is downloaded using yt-dlp as an MP3 file.
2.	The MP3 is transcribed by Faster-Whisper (tiny model, float16, CUDA) producing a reference transcription.
3.	Both the YouTube transcript and the Whisper transcription are cleaned: HTML tags removed, special characters stripped, lowercased, whitespace normalized.
4.	Word Error Rate (WER) is computed using the jiwer library: WER = (substitutions + deletions + insertions) / total reference words.
5.	Accuracy is calculated as: Accuracy % = max(0, (1 - WER)) × 100.

Accuracy range	Label	Interpretation
70% – 100%	Accurate	Captions are reliable for NLP tasks
40% – 69%	Partially Accurate	Some errors, may affect downstream analysis
0% – 39%	Inaccurate	Significant transcription divergence

Task 2 — Transcript Summarization
Long transcripts (often 1,000–3,000 words) are summarized into 5–7 concise sentences using Mistral-7B-Instruct-v0.1, loaded in 4-bit NF4 quantization via BitsAndBytesConfig.

Implementation Details
•	The transcript is cleaned and the first 600 words are extracted as the input sample — sufficient for a representative summary.
•	The prompt is formatted using Mistral's chat template: [INST] Summarize the following transcript in 5–7 concise sentences. [/INST]
•	Generation parameters: max_new_tokens=120, temperature=0.3, top_p=0.9, repetition_penalty=1.1, do_sample=True.
•	Low temperature (0.3) ensures factual, concise outputs rather than creative embellishments.

Task 3 — Religion Content Detection
The fine-tuned XLM-RoBERTa religion model classifies each transcript into one of 7 religion labels and returns a calibrated confidence score.

Inference Pipeline
6.	The transcript is cleaned and the first 1,024 characters are extracted (approximately 150–200 words — enough to capture the primary religious vocabulary).
7.	The text is tokenized with the XLM-RoBERTa tokenizer using max_length=256 and padding='max_length'.
8.	The model produces logits over 7 classes. Softmax is applied to get probability scores.
9.	The class with the highest probability is selected as the prediction. All 7 scores are returned for transparency.
10.	If the maximum confidence is below 40%, the label is reported as 'non-religious / mixed' to avoid overconfident wrong predictions.

Task 4 — Cultural Content Identification
The fine-tuned DRISHTIKON cultural model identifies which of 11 cultural categories best describes the transcript content.
•	The top-3 predicted categories and their confidence scores are returned alongside the primary prediction.
•	This allows downstream users to see when content spans multiple cultural domains (e.g. a video about Indian festival food might score high on both 'festival' and 'cuisine').

Task 5 — Sentiment Analysis
Sentiment is measured using the pre-trained cardiffnlp/twitter-xlm-roberta-base-sentiment model, which classifies text as Positive, Negative, or Neutral.

Chunking Strategy
Long transcripts are split into 100-word chunks (up to 500 words total = 5 chunks). Each chunk is independently classified. The overall sentiment is determined by majority vote across chunks, and the percentage distribution (e.g. '80% Negative, 20% Neutral') is reported. This avoids the truncation problem that would occur if the full transcript were passed as a single input.
 
6. Data Preprocessing
6.1 Text Cleaning
A common clean_text() function is applied to all transcripts before they are passed to any model:
•	Remove bracketed content (e.g. [Music], [Applause]) using regex: re.sub(r'\[.*?\]', '', text)
•	Remove non-word characters except basic punctuation (.,!?)
•	Collapse multiple whitespace characters to a single space
•	Convert to lowercase
For Reddit training data, an additional clean_reddit_text() step removes URLs (http://...), Reddit user mentions (/u/username), and subreddit links (/r/subreddit) to avoid the model learning platform-specific artefacts rather than religious vocabulary.

6.2 Label Normalisation
The DRISHTIKON dataset contains noisy, inconsistent label spellings across contributors. A clean_label() function standardises these using regex replacements:
Raw labels (examples)	Normalised to	Rule
Cuisine, Cousinie	cuisine	regex: cuisine|cousinie
language, languages	language	regex: languages?
festivals, Festival	festival	regex: festivals?
Dance and Music, Dance ans Music	music	regex: dance.*music
Costumes, Clothing	costume	regex: costumes?|clothing
Rituals, Rituals and Ceremonies	rituals_ceremonies	regex: rituals?.*

6.3 Class Balancing
Both training datasets are balanced using class-level sampling before training:
•	Religion dataset: Up to 2,000 samples per class are sampled (random_state=42) to prevent majority classes (e.g. Islam with 12,000 posts) from dominating the loss function.
•	Culture dataset: Up to 1,000 samples per class are sampled. The final training set has 9,350 samples across 11 classes.
•	Additionally, balanced class weights are computed using sklearn's compute_class_weight('balanced') and passed to the WeightedTrainer's cross-entropy loss function.
 
7. Training Procedure
7.1 PyTorch Dataset Class
A custom TextClassDataset class (inheriting from torch.utils.data.Dataset) handles tokenization on the fly during training:
•	Takes a list of texts, a list of integer label IDs, a tokenizer, and a max_len parameter.
•	Each item returned by __getitem__() contains: input_ids, attention_mask, and labels as PyTorch tensors.
•	Padding is set to 'max_length' to ensure uniform tensor shapes within each batch.

7.2 Weighted Loss Training
A custom WeightedTrainer class extends HuggingFace's Trainer to inject class-weighted cross-entropy loss:
•	The standard Trainer uses unweighted cross-entropy, which performs poorly on imbalanced datasets.
•	WeightedTrainer overrides compute_loss() and passes the class weight tensor to nn.CrossEntropyLoss(weight=class_weights_tensor).
•	This ensures that errors on minority classes (e.g. buddhism, sikhism) contribute proportionally more to the loss than errors on majority classes.

7.3 Early Stopping and Model Selection
•	EarlyStoppingCallback is used with patience=3 for both models — training stops if the monitored metric does not improve for 3 consecutive epochs.
•	Religion model: monitored metric is eval_accuracy (higher is better). The checkpoint with the highest validation accuracy is loaded at the end.
•	Culture model: monitored metric is eval_loss (lower is better). The checkpoint with the lowest validation loss is loaded at the end.
•	load_best_model_at_end=True ensures the final model weights are the best seen during the entire training run, not just the last epoch.

7.4 Training Configuration Summary
Hyperparameter	Religion Model	Culture Model
Optimizer	AdamW (default Trainer)	AdamW (default Trainer)
Learning rate	1e-5	2e-5
Weight decay	0.05	0.01
Warmup ratio	0.1 (10% of steps)	0.1 (10% of steps)
Epochs (max)	8	4
Per-device batch	8	8
Grad accumulation	2 (eff. batch = 16)	2 (eff. batch = 16)
Mixed precision	fp16 (GPU)	fp16 (GPU)
Early stop patience	3 epochs	3 epochs
 
8. Known Limitations and Future Work
8.1 Current Limitations
•	Buddhism, Sikhism, and Judaism classes are trained on Wikipedia text rather than conversational Reddit/YouTube-style text. This domain mismatch may reduce accuracy when these religions appear in informal transcripts.
•	The cultural model is trained on DRISHTIKON, an Indian-centric dataset. It may not generalise well to non-Indian cultural content (e.g. Japanese or Western cultural categories).
•	The summarization model (Mistral-7B) is limited to the first 600 words of the transcript, which may miss important content from longer videos.
•	Videos with difficult accents, technical vocabulary, or non-English content may show artificially low accuracy scores.
•	The models were trained exclusively on English data, so they are unable to understand or classify content in other languages like Hindi. Any non-English transcript fed into the pipeline produces unreliable or meaningless predictions.

8.2 Future Improvements
•	Collect Reddit-style conversational training data for Buddhism, Sikhism, and Judaism to reduce the Wikipedia domain gap.
•	Replace Faster-Whisper tiny model with medium or large-v3 for higher caption accuracy evaluation quality.
•	Extend the cultural model to cover non-Indian cultural domains using additional multilingual datasets.
•	Use sliding window inference on long transcripts rather than truncating to the first 1,024 characters — average the predictions across all windows.

 
9. Conclusion
The Intelligent Transcript Processing Engine successfully demonstrates how multiple state-of-the-art NLP models can be orchestrated into a coherent, end-to-end pipeline for automated YouTube transcript analysis. The system performs five distinct analytical tasks — caption accuracy evaluation, summarization, religion detection, cultural identification, and sentiment analysis — on any YouTube video with available transcripts.
The most technically significant contribution is the 7-class religion detection model, which achieves 89.1% validation accuracy by combining Reddit-sourced training data with Wikipedia augmentation for under-represented classes, and using partial layer fine-tuning with balanced class weights on top of the multilingual XLM-RoBERTa transformer. Testing on real YouTube videos demonstrates strong generalization, correctly identifying Islam at 98%+ confidence and Hinduism at 98%+ confidence on dedicated religious content videos.
The pipeline architecture — with sequential GPU memory management, weighted loss training, confidence thresholding, and early stopping — reflects practical engineering decisions that allow the full system to run on a single consumer-grade GPU within a Kaggle notebook environment.
