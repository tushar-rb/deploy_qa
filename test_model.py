from transformers import pipeline

def test_qa_model():
    """Test the question answering model with a simple example"""
    print("Loading QA pipeline...")
    qa = pipeline("question-answering", model="distilbert-base-cased-distilled-squad")
    
    # Test with a simple example
    context = "The Transformers library is a powerful tool for natural language processing. Created by Hugging Face, it provides pre-trained models that can be used for various tasks like question answering, text classification, and more."
    question = "Who created the Transformers library?"
    
    print(f"Context: {context}")
    print(f"Question: {question}")
    
    result = qa(question=question, context=context)
    
    print(f"Answer: {result['answer']}")
    print(f"Score: {result['score']}")
    print(f"Start: {result['start']}, End: {result['end']}")
    
    return result

if __name__ == "__main__":
    test_qa_model()