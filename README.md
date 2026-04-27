# SpamDetection GPT

A consolidated portfolio repository for a group project focused on spam and phishing email classification. This repo brings together the main model experiments, ensemble work, and backend API into one place so the overall system is easier to understand and demonstrate.

## Project Summary

The project explores multiple approaches to spam detection:

- a custom decoder-only transformer inspired by GPT-style architectures
- an encoder-only transformer for sequence classification
- a Hugging Face BERT-based fine-tuned classifier
- an ensemble layer that combines model outputs
- a Flask backend that exposes prediction endpoints and generates report summaries

The goal was to compare different NLP architectures for classifying email or message content as spam or ham, then package the work into a usable inference workflow.

## Repository Note

This was originally developed as a group project across several separate repositories. For portfolio purposes, the codebase has been reorganized here into a single parent repository that presents the full system in one place.

If you are viewing this as part of my portfolio, the structure below reflects the major components I worked with during the project rather than a single monolithic codebase created from day one.

## My Contribution

Update this section before publishing so the repository clearly reflects your role.

Example points you can customize:

- implemented or extended model training and inference pipelines
- contributed to the backend API integration for predictions
- helped evaluate model performance across decoder, encoder, and ensemble approaches
- worked on experiment setup, data preparation, reporting, or documentation

Recommended final wording:

> This was a group project. My main contributions were [replace this with your work: model development, backend integration, evaluation, data processing, documentation, etc.].

## Project Components

### `backend/`

Flask-based API service for model inference. The backend exposes endpoints for prediction and returns structured output, including generated summaries or report-style responses.

### `SpamGPT-Decoder-Only/`

Custom decoder-only transformer implementation for spam detection. This folder includes model configuration, training, inference, evaluation helpers, and supporting scripts.

### `Encoder_Only/`

Encoder-only transformer experimentation for classification tasks, including training utilities, inference code, data preparation, and attention visualization work.

### `HF-bert-finetuned/`

Hugging Face transformer-based spam classification work, including fine-tuning utilities and project scaffolding for BERT-style models.

### `EnsembleModel/`

Combined-model approach that brings together decoder and encoder predictions. This folder includes ensemble inference, evaluation scripts, and related training code.

## High-Level Architecture

```text
Input email/message
        |
        v
Multiple model pipelines
  - Decoder-only SpamGPT
  - Encoder-only transformer
  - Fine-tuned BERT model
        |
        v
Ensemble evaluation / comparison
        |
        v
Backend API for prediction output and reporting
```

## Tech Stack

- Python
- PyTorch
- Hugging Face Transformers
- Flask
- scikit-learn
- Jupyter notebooks
- Go (used in some data-processing utilities)

## Folder Structure

```text
SpamDetection-GPT/
├── README.md
├── .gitignore
├── backend/
├── Encoder_Only/
├── EnsembleModel/
├── HF-bert-finetuned/
└── SpamGPT-Decoder-Only/
```

## Running the Project

There is not a single unified entry point yet because this repo combines work that originally lived in separate repositories. The best way to explore it is by component:

1. Start with `backend/` if you want to inspect the API layer.
2. Use `SpamGPT-Decoder-Only/` for the custom decoder model workflow.
3. Use `Encoder_Only/` for encoder-only experiments and supporting notebooks.
4. Use `HF-bert-finetuned/` for the Hugging Face fine-tuning pipeline.
5. Use `EnsembleModel/` for combined-model inference and evaluation.

Each subfolder contains its own scripts, dependencies, and project notes from the original work.

## Suggested Next Cleanup

Before publishing widely, I recommend:

1. replacing the `My Contribution` section with your exact role
2. adding screenshots, metrics, or sample outputs
3. trimming any large generated artifacts or unused files
4. adding a license if your course or team arrangement allows it
5. pinning one or two example commands in each major subfolder README

## Portfolio Positioning

This repository showcases:

- applied NLP classification work
- experimentation across multiple transformer architectures
- backend integration for serving predictions
- comparative evaluation and ensemble modeling
- collaboration within a larger team project
