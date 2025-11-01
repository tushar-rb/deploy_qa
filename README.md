# Hugging Face Question Answering App

This is a Streamlit application that uses Hugging Face transformers to answer questions based on provided context.

## Features

- Input context text and ask questions about it
- Uses DistilBERT model for fast and accurate question answering
- Shows confidence score and answer location in the context
- Streamlit Cloud ready deployment

## How to Use

1. Enter your context text in the first text area
2. Type your question in the question input field
3. Click "Get Answer" to get the response from the model

## Model Used

The application uses `distilbert-base-cased-distilled-squad` model from Hugging Face transformers library, which is a distilled version of BERT trained on the SQuAD dataset for question answering tasks.

## Deployment

This app is ready to be deployed on Streamlit Cloud. Simply connect your GitHub repository to Streamlit Cloud and it will automatically install the dependencies from `requirements.txt`.

## Local Development

To run this application locally:

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Run the app:
   ```bash
   streamlit run app.py
   ```