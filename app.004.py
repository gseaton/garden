# Biblical Study LLM Platform
# Requirements: pip install fastapi uvicorn langchain langchain-huggingface transformers torch pymongo jinja2 python-multipart datasets accelerate

import os
import uuid
from typing import Dict, List, Optional, Any
from datetime import datetime
import json

# FastAPI imports
from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# LangChain imports
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
try:
    from langchain_community.vectorstores import FAISS
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False
    print("Warning: FAISS not available. Using in-memory vector store instead.")
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain_community.llms.huggingface_pipeline import HuggingFacePipeline

# Hugging Face imports
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    pipeline,
    BitsAndBytesConfig
)
from datasets import Dataset
import torch

# MongoDB imports
from pymongo import MongoClient
from pymongo.errors import ConnectionFailure

# Jinja2 imports
from jinja2 import Template

# Initialize FastAPI app
app = FastAPI(title="Biblical Study LLM Platform", version="1.0.0")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# MongoDB configuration
MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017/")
DB_NAME = "biblical_study_db"

# Initialize MongoDB client
try:
    client = MongoClient(MONGO_URI)
    db = client[DB_NAME]
    client.admin.command('ping')
    print("MongoDB connected successfully")
except ConnectionFailure:
    print("MongoDB connection failed")

# Collections
texts_collection = db["biblical_texts"]
models_collection = db["trained_models"]
queries_collection = db["queries"]
training_data_collection = db["training_data"]

# Global variables for model and chain
llm_chain = None
embeddings = None
vector_store = None

# Pydantic models
class QueryRequest(BaseModel):
    question: str
    context: Optional[str] = None
    translation: Optional[str] = "KJV"

class TrainingDataUpload(BaseModel):
    text_type: str  # bible_translation, concordance, commentary, study_notes
    source: str
    content: str
    metadata: Optional[Dict[str, Any]] = {}

class TrainingConfig(BaseModel):
    model_name: str = "microsoft/phi-2"
    epochs: int = 3
    batch_size: int = 4
    learning_rate: float = 5e-5
    max_length: int = 512

# HTML Templates using Jinja2
home_template = Template("""
<!DOCTYPE html>
<html>
<head>
    <title>Biblical Study LLM Platform</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 40px; background-color: #f5f5f5; }
        .container { max-width: 800px; margin: 0 auto; background: white; padding: 20px; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }
        h1 { color: #333; text-align: center; }
        .section { margin: 20px 0; padding: 15px; background: #f9f9f9; border-radius: 5px; }
        input, textarea { width: 100%; padding: 10px; margin: 5px 0; border: 1px solid #ddd; border-radius: 4px; }
        button { background: #4CAF50; color: white; padding: 10px 20px; border: none; border-radius: 4px; cursor: pointer; }
        button:hover { background: #45a049; }
        .result { margin-top: 20px; padding: 15px; background: #e8f5e9; border-radius: 5px; }
    </style>
</head>
<body>
    <div class="container">
        <h1>Biblical Study LLM Platform</h1>
        
        <div class="section">
            <h2>Ask a Question</h2>
            <form id="queryForm">
                <textarea id="question" placeholder="Enter your biblical question..." rows="4"></textarea>
                <select id="translation">
                    <option value="KJV">King James Version</option>
                    <option value="NIV">New International Version</option>
                    <option value="ESV">English Standard Version</option>
                </select>
                <button type="submit">Submit Question</button>
            </form>
            <div id="result" class="result" style="display:none;"></div>
        </div>
        
        <div class="section">
            <h2>Upload Training Data</h2>
            <form id="uploadForm">
                <select id="textType">
                    <option value="bible_translation">Bible Translation</option>
                    <option value="concordance">Concordance</option>
                    <option value="commentary">Commentary</option>
                    <option value="study_notes">Study Notes</option>
                </select>
                <input type="text" id="source" placeholder="Source (e.g., Matthew Henry Commentary)">
                <textarea id="content" placeholder="Paste text content here..." rows="6"></textarea>
                <button type="submit">Upload Training Data</button>
            </form>
        </div>
    </div>
    
    <script>
        document.getElementById('queryForm').onsubmit = async (e) => {
            e.preventDefault();
            const question = document.getElementById('question').value;
            const translation = document.getElementById('translation').value;
            
            const response = await fetch('/api/query', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({question, translation})
            });
            
            const data = await response.json();
            const resultDiv = document.getElementById('result');
            resultDiv.style.display = 'block';
            resultDiv.innerHTML = '<h3>Answer:</h3><p>' + data.answer + '</p>';
            if (data.sources) {
                resultDiv.innerHTML += '<h4>Sources:</h4><ul>' + 
                    data.sources.map(s => '<li>' + s + '</li>').join('') + '</ul>';
            }
        };
        
        document.getElementById('uploadForm').onsubmit = async (e) => {
            e.preventDefault();
            const textType = document.getElementById('textType').value;
            const source = document.getElementById('source').value;
            const content = document.getElementById('content').value;
            
            const response = await fetch('/api/upload-training-data', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({text_type: textType, source, content})
            });
            
            const data = await response.json();
            alert(data.message || 'Upload successful!');
        };
    </script>
</body>
</html>
""")

# Helper functions
def generate_uuid():
    """Generate UUID4 string for MongoDB _id"""
    return str(uuid.uuid4())

def save_to_mongodb(collection, data: Dict[str, Any]) -> str:
    """Save dictionary to MongoDB with UUID4 _id"""
    data["_id"] = generate_uuid()
    data["created_at"] = datetime.utcnow()
    collection.insert_one(data)
    return data["_id"]

def load_model_and_tokenizer(model_name: str = "microsoft/phi-2"):
    """Load Hugging Face model and tokenizer"""
    try:
        # Configure for efficient loading
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4"
        )
        
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        tokenizer.pad_token = tokenizer.eos_token
        
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True
        )
        
        return model, tokenizer
    except Exception as e:
        print(f"Error loading model: {e}")
        # Fallback to a smaller model
        tokenizer = AutoTokenizer.from_pretrained("gpt2")
        model = AutoModelForCausalLM.from_pretrained("gpt2")
        return model, tokenizer

def initialize_llm_chain():
    """Initialize the LangChain pipeline with local LLM"""
    global llm_chain, embeddings, vector_store
    
    # Load model and tokenizer
    model, tokenizer = load_model_and_tokenizer()
    
    # Create HuggingFace pipeline
    pipe = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=512,
        temperature=0.7,
        top_p=0.9,
        repetition_penalty=1.1
    )
    
    # Create LangChain LLM
    llm = HuggingFacePipeline(pipeline=pipe)
    
    # Initialize embeddings
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    
    # Create prompt template for biblical questions
    prompt_template = """You are a knowledgeable biblical scholar with expertise in multiple translations and interpretations.
    Use the following context to answer the question. Be ecumenical and respectful of different Christian traditions.
    
    Context: {context}
    
    Question: {question}
    
    Provide a comprehensive answer drawing from the context, being careful to represent different perspectives where they exist.
    
    Answer:"""
    
    PROMPT = PromptTemplate(
        template=prompt_template,
        input_variables=["context", "question"]
    )
    
    # Initialize with empty vector store (will be populated with training data)
    texts = ["Biblical study platform initialized."]
    
    if FAISS_AVAILABLE:
        vector_store = FAISS.from_texts(texts, embeddings)
    else:
        # Fallback to simple in-memory storage
        from langchain_community.vectorstores import InMemoryVectorStore
        vector_store = InMemoryVectorStore(embedding=embeddings)
        vector_store.add_texts(texts)
    
    # Create retrieval chain
    llm_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vector_store.as_retriever(search_kwargs={"k": 5}),
        chain_type_kwargs={"prompt": PROMPT},
        return_source_documents=True
    )

def prepare_training_data(texts: List[Dict[str, Any]]) -> Dataset:
    """Prepare training data for fine-tuning"""
    training_examples = []
    
    for text in texts:
        # Create Q&A pairs from biblical texts
        content = text.get("content", "")
        source = text.get("source", "Unknown")
        text_type = text.get("text_type", "general")
        
        # Split content into chunks
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50
        )
        chunks = splitter.split_text(content)
        
        for chunk in chunks:
            # Create synthetic Q&A pairs
            if text_type == "bible_translation":
                question = f"What does {source} say about this passage?"
                answer = chunk
            elif text_type == "commentary":
                question = f"What commentary is provided on this biblical topic?"
                answer = f"According to {source}: {chunk}"
            elif text_type == "concordance":
                question = f"Where can I find references to this topic in the Bible?"
                answer = f"The concordance shows: {chunk}"
            else:
                question = f"What study notes are available on this topic?"
                answer = f"Study notes from {source}: {chunk}"
            
            training_examples.append({
                "instruction": question,
                "input": "",
                "output": answer
            })
    
    return Dataset.from_list(training_examples)

def fine_tune_model(model_name: str, training_config: TrainingConfig):
    """Fine-tune the model on biblical texts"""
    # Load training data from MongoDB
    training_texts = list(training_data_collection.find({}))
    
    if not training_texts:
        raise ValueError("No training data available")
    
    # Prepare dataset
    dataset = prepare_training_data(training_texts)
    
    # Load model and tokenizer
    model, tokenizer = load_model_and_tokenizer(model_name)
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir=f"./biblical_model_{generate_uuid()}",
        num_train_epochs=training_config.epochs,
        per_device_train_batch_size=training_config.batch_size,
        warmup_steps=100,
        logging_steps=10,
        save_strategy="epoch",
        evaluation_strategy="no",
        learning_rate=training_config.learning_rate,
        fp16=True,
        gradient_checkpointing=True,
        gradient_accumulation_steps=4,
    )
    
    # Create trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        tokenizer=tokenizer,
    )
    
    # Fine-tune
    trainer.train()
    
    # Save model info to MongoDB
    model_info = {
        "_id": generate_uuid(),
        "model_name": model_name,
        "training_config": training_config.dict(),
        "trained_on": datetime.utcnow(),
        "num_examples": len(dataset)
    }
    models_collection.insert_one(model_info)
    
    return model_info["_id"]

# API Routes
@app.get("/", response_class=HTMLResponse)
async def home():
    """Render home page"""
    return home_template.render()

@app.post("/api/query")
async def query_biblical_text(request: QueryRequest):
    """Query the biblical study system"""
    try:
        if not llm_chain:
            raise HTTPException(status_code=503, detail="Model not initialized")
        
        # Process query
        result = llm_chain({"query": request.question})
        
        # Save query to MongoDB
        query_data = {
            "_id": generate_uuid(),
            "question": request.question,
            "answer": result["result"],
            "translation": request.translation,
            "timestamp": datetime.utcnow()
        }
        queries_collection.insert_one(query_data)
        
        # Extract sources
        sources = []
        if "source_documents" in result:
            sources = [doc.page_content[:100] + "..." for doc in result["source_documents"]]
        
        return {
            "answer": result["result"],
            "sources": sources,
            "query_id": query_data["_id"]
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/upload-training-data")
async def upload_training_data(data: TrainingDataUpload):
    """Upload biblical texts for training"""
    try:
        # Save to MongoDB
        training_data = {
            "_id": generate_uuid(),
            "text_type": data.text_type,
            "source": data.source,
            "content": data.content,
            "metadata": data.metadata,
            "uploaded_at": datetime.utcnow()
        }
        training_data_collection.insert_one(training_data)
        
        # Update vector store if initialized
        if vector_store and embeddings:
            # Split text
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=500,
                chunk_overlap=50
            )
            texts = splitter.split_text(data.content)
            
            # Add to vector store
            metadatas = [{"source": data.source, "type": data.text_type} for _ in texts]
            vector_store.add_texts(texts, metadatas=metadatas)
        
        return {
            "message": "Training data uploaded successfully",
            "id": training_data["_id"]
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/train")
async def train_model(config: TrainingConfig):
    """Trigger model fine-tuning"""
    try:
        model_id = fine_tune_model(config.model_name, config)
        return {
            "message": "Model training started",
            "model_id": model_id
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/training-data")
async def get_training_data(limit: int = 10):
    """Get list of uploaded training data"""
    try:
        data = list(training_data_collection.find({}, {
            "_id": 1,
            "text_type": 1,
            "source": 1,
            "uploaded_at": 1
        }).limit(limit).sort("uploaded_at", -1))
        
        return {"training_data": data}
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/queries")
async def get_queries(limit: int = 10):
    """Get recent queries"""
    try:
        queries = list(queries_collection.find({}, {
            "_id": 1,
            "question": 1,
            "translation": 1,
            "timestamp": 1
        }).limit(limit).sort("timestamp", -1))
        
        return {"queries": queries}
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.on_event("startup")
async def startup_event():
    """Initialize models on startup"""
    print("Initializing Biblical Study LLM Platform...")
    try:
        initialize_llm_chain()
        print("Platform initialized successfully!")
    except Exception as e:
        print(f"Failed to initialize platform: {e}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

