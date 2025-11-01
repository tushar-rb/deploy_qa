import streamlit as st
from transformers import pipeline

# Set up the page configuration
st.set_page_config(
    page_title="Hugging Face QA Model",
    page_icon="🤖",
    layout="wide"
)

# Add title and description
st.title("🤖 Hugging Face Question Answering Model")
st.markdown("""
This application uses a pre-trained transformer model from Hugging Face to answer questions based on provided context.
Simply enter your context and question below, and the model will find the answer within the context.
""")

# Initialize the question-answering pipeline
@st.cache_resource
def load_qa_pipeline():
    """Load the question-answering pipeline from Hugging Face"""
    qa_pipeline = pipeline(
        "question-answering",
        model="distilbert-base-cased-distilled-squad"
    )
    return qa_pipeline

# Create input fields for context and question
with st.form(key='qa_form'):
    context = st.text_area(
        "Context", 
        height=200,
        placeholder="Enter the context where the answer should be found...",
        help="Provide the text that contains the information needed to answer your question"
    )
    
    question = st.text_input(
        "Question",
        placeholder="Enter your question...",
        help="Ask a question related to the context provided above"
    )
    
    submit_button = st.form_submit_button(label='Get Answer')

# Process the inputs when the form is submitted
if submit_button:
    if not context.strip():
        st.error("Please provide a context.")
    elif not question.strip():
        st.error("Please provide a question.")
    else:
        # Show a spinner while processing
        with st.spinner("Analyzing the context and generating the answer..."):
            try:
                # Load the QA pipeline
                qa = load_qa_pipeline()
                
                # Get the answer from the model
                result = qa(question=question, context=context)
                
                # Display the results
                col1, col2 = st.columns(2)
                
                with col1:
                    st.subheader("Question")
                    st.write(question)
                
                with col2:
                    st.subheader("Context (truncated)")
                    # Show a truncated version of the context for display
                    truncated_context = context if len(context) < 300 else context[:300] + "..."
                    st.write(truncated_context)
                
                st.subheader("Answer")
                st.success(result["answer"])
                
                # Show additional information
                st.markdown(f"**Confidence Score**: {result['score']:.4f}")
                st.markdown(f"**Answer Location**: Start at position {result['start']} to {result['end']}")
                
            except Exception as e:
                st.error(f"An error occurred: {str(e)}")
                st.info("Please check your inputs and try again.")

# Add some example content
st.markdown("---")
st.subheader("Example")
st.markdown("""
**Context**: The Transformers library is a powerful tool for natural language processing. Created by Hugging Face, it provides pre-trained models that can be used for various tasks like question answering, text classification, and more.

**Question**: Who created the Transformers library?
""")

# Add footer information
st.markdown("---")
st.markdown("Built with [Hugging Face Transformers](https://huggingface.co/transformers/) and [Streamlit](https://streamlit.io/)")