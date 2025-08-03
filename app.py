# Biblical Study LLM Platform
# Requirements: pip install fastapi uvicorn langchain langchain-huggingface transformers torch pymongo jinja2 python-multipart datasets accelerate

import os
import uuid
from typing import Dict, List, Optional, Any
from datetime import datetime
import json
import io
import docx
import PyPDF2
import csv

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
        input, textarea, select { width: 100%; padding: 10px; margin: 5px 0; border: 1px solid #ddd; border-radius: 4px; }
        button { background: #4CAF50; color: white; padding: 10px 20px; border: none; border-radius: 4px; cursor: pointer; }
        button:hover { background: #45a049; }
        .result { margin-top: 20px; padding: 15px; background: #e8f5e9; border-radius: 5px; }
        .file-info { margin: 10px 0; padding: 10px; background: #e3f2fd; border-radius: 4px; }
        .upload-area { border: 2px dashed #ccc; padding: 20px; text-align: center; margin: 10px 0; }
        .upload-area.dragover { background: #e8f5e9; border-color: #4CAF50; }
        .progress { width: 100%; height: 20px; background: #f0f0f0; border-radius: 10px; margin: 10px 0; overflow: hidden; }
        .progress-bar { height: 100%; background: #4CAF50; width: 0%; transition: width 0.3s; }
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
            <div class="upload-area" id="uploadArea">
                <p>Drag and drop files here or click to select</p>
                <input type="file" id="fileInput" multiple accept=".txt,.pdf,.docx,.csv,.json" style="display:none;">
            </div>
            <div id="fileList"></div>
            <form id="uploadForm">
                <select id="textType">
                    <option value="bible_translation">Bible Translation</option>
                    <option value="concordance">Concordance</option>
                    <option value="commentary">Commentary</option>
                    <option value="study_notes">Study Notes</option>
                    <option value="lexicon">Lexicon/Dictionary</option>
                    <option value="cross_references">Cross References</option>
                </select>
                <input type="text" id="source" placeholder="Source (e.g., Matthew Henry Commentary, Strong's Concordance)">
                <textarea id="additionalMetadata" placeholder="Additional metadata (JSON format, optional)" rows="2"></textarea>
                <button type="submit" id="uploadButton" disabled>Upload Selected Files</button>
                <div class="progress" style="display:none;">
                    <div class="progress-bar"></div>
                </div>
            </form>
        </div>
        
        <div class="section">
            <h2>Manual Text Input</h2>
            <form id="manualUploadForm">
                <select id="manualTextType">
                    <option value="bible_translation">Bible Translation</option>
                    <option value="concordance">Concordance</option>
                    <option value="commentary">Commentary</option>
                    <option value="study_notes">Study Notes</option>
                </select>
                <input type="text" id="manualSource" placeholder="Source">
                <textarea id="content" placeholder="Paste text content here..." rows="6"></textarea>
                <button type="submit">Upload Text</button>
            </form>
        </div>
    </div>
    
    <script>
        let selectedFiles = [];
        
        // Drag and drop functionality
        const uploadArea = document.getElementById('uploadArea');
        const fileInput = document.getElementById('fileInput');
        const fileList = document.getElementById('fileList');
        const uploadButton = document.getElementById('uploadButton');
        
        uploadArea.addEventListener('click', () => fileInput.click());
        
        uploadArea.addEventListener('dragover', (e) => {
            e.preventDefault();
            uploadArea.classList.add('dragover');
        });
        
        uploadArea.addEventListener('dragleave', () => {
            uploadArea.classList.remove('dragover');
        });
        
        uploadArea.addEventListener('drop', (e) => {
            e.preventDefault();
            uploadArea.classList.remove('dragover');
            handleFiles(e.dataTransfer.files);
        });
        
        fileInput.addEventListener('change', (e) => {
            handleFiles(e.target.files);
        });
        
        function handleFiles(files) {
            selectedFiles = Array.from(files);
            displayFiles();
            uploadButton.disabled = selectedFiles.length === 0;
        }
        
        function displayFiles() {
            fileList.innerHTML = '';
            selectedFiles.forEach((file, index) => {
                const fileInfo = document.createElement('div');
                fileInfo.className = 'file-info';
                fileInfo.innerHTML = `
                    <strong>${file.name}</strong> (${formatFileSize(file.size)})
                    <button onclick="removeFile(${index})" style="float:right; background:#f44336;">Remove</button>
                `;
                fileList.appendChild(fileInfo);
            });
        }
        
        function removeFile(index) {
            selectedFiles.splice(index, 1);
            displayFiles();
            uploadButton.disabled = selectedFiles.length === 0;
        }
        
        function formatFileSize(bytes) {
            if (bytes < 1024) return bytes + ' bytes';
            else if (bytes < 1048576) return Math.round(bytes / 1024) + ' KB';
            else return Math.round(bytes / 1048576) + ' MB';
        }
        
        // Query form submission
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
        
        // File upload form submission
        document.getElementById('uploadForm').onsubmit = async (e) => {
            e.preventDefault();
            
            const textType = document.getElementById('textType').value;
            const source = document.getElementById('source').value;
            const additionalMetadata = document.getElementById('additionalMetadata').value;
            
            const progressBar = document.querySelector('.progress-bar');
            document.querySelector('.progress').style.display = 'block';
            
            let metadata = {};
            if (additionalMetadata) {
                try {
                    metadata = JSON.parse(additionalMetadata);
                } catch (e) {
                    alert('Invalid JSON in metadata field');
                    return;
                }
            }
            
            for (let i = 0; i < selectedFiles.length; i++) {
                const file = selectedFiles[i];
                const formData = new FormData();
                formData.append('file', file);
                formData.append('text_type', textType);
                formData.append('source', source || file.name);
                formData.append('metadata', JSON.stringify(metadata));
                
                try {
                    const response = await fetch('/api/upload-file', {
                        method: 'POST',
                        body: formData
                    });
                    
                    const data = await response.json();
                    progressBar.style.width = ((i + 1) / selectedFiles.length * 100) + '%';
                    
                    if (!response.ok) {
                        alert(`Error uploading ${file.name}: ${data.detail}`);
                    }
                } catch (error) {
                    alert(`Error uploading ${file.name}: ${error.message}`);
                }
            }
            
            alert('Upload complete!');
            selectedFiles = [];
            displayFiles();
            uploadButton.disabled = true;
            document.querySelector('.progress').style.display = 'none';
            progressBar.style.width = '0%';
        };
        
        // Manual upload form submission
        document.getElementById('manualUploadForm').onsubmit = async (e) => {
            e.preventDefault();
            const textType = document.getElementById('manualTextType').value;
            const source = document.getElementById('manualSource').value;
            const content = document.getElementById('content').value;
            
            const response = await fetch('/api/upload-training-data', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({text_type: textType, source, content})
            });
            
            const data = await response.json();
            alert(data.message || 'Upload successful!');
            document.getElementById('content').value = '';
        };
    </script>
</body>
</html>
""")

# Helper functions
def extract_text_from_pdf(file_content: bytes) -> str:
    """Extract text from PDF file"""
    try:
        pdf_reader = PyPDF2.PdfReader(io.BytesIO(file_content))
        text = ""
        for page in pdf_reader.pages:
            text += page.extract_text() + "\n"
        return text
    except Exception as e:
        raise ValueError(f"Error reading PDF: {str(e)}")

def extract_text_from_docx(file_content: bytes) -> str:
    """Extract text from DOCX file"""
    try:
        doc = docx.Document(io.BytesIO(file_content))
        text = ""
        for paragraph in doc.paragraphs:
            text += paragraph.text + "\n"
        return text
    except Exception as e:
        raise ValueError(f"Error reading DOCX: {str(e)}")

def extract_text_from_csv(file_content: bytes) -> str:
    """Extract text from CSV file"""
    try:
        text_content = file_content.decode('utf-8')
        csv_reader = csv.reader(io.StringIO(text_content))
        text = ""
        for row in csv_reader:
            text += " ".join(row) + "\n"
        return text
    except Exception as e:
        raise ValueError(f"Error reading CSV: {str(e)}")

def process_uploaded_file(file: UploadFile) -> str:
    """Process uploaded file and extract text based on file type"""
    content = file.file.read()
    filename = file.filename.lower()
    
    if filename.endswith('.pdf'):
        return extract_text_from_pdf(content)
    elif filename.endswith('.docx'):
        return extract_text_from_docx(content)
    elif filename.endswith('.txt'):
        return content.decode('utf-8', errors='ignore')
    elif filename.endswith('.csv'):
        return extract_text_from_csv(content)
    elif filename.endswith('.json'):
        try:
            data = json.loads(content.decode('utf-8'))
            # If it's a structured format, convert to text
            if isinstance(data, dict):
                return json.dumps(data, indent=2)
            elif isinstance(data, list):
                return "\n".join([json.dumps(item) for item in data])
            else:
                return str(data)
        except:
            raise ValueError("Invalid JSON file")
    else:
        raise ValueError(f"Unsupported file type: {filename}")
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

@app.post("/api/upload-file")
async def upload_file(
    file: UploadFile = File(...),
    text_type: str = Form(...),
    source: str = Form(...),
    metadata: str = Form("{}")
):
    """Upload a file containing biblical texts for training"""
    try:
        # Parse metadata
        try:
            metadata_dict = json.loads(metadata)
        except:
            metadata_dict = {}
        
        # Process file based on type
        try:
            text_content = process_uploaded_file(file)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        
        # Save to MongoDB
        training_data = {
            "_id": generate_uuid(),
            "text_type": text_type,
            "source": source,
            "content": text_content,
            "metadata": metadata_dict,
            "filename": file.filename,
            "file_type": file.filename.split('.')[-1].lower(),
            "file_size": len(text_content),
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
            texts = splitter.split_text(text_content)
            
            # Add to vector store with metadata
            metadatas = [{
                "source": source,
                "type": text_type,
                "filename": file.filename
            } for _ in texts]
            
            if FAISS_AVAILABLE:
                vector_store.add_texts(texts, metadatas=metadatas)
            else:
                vector_store.add_texts(texts)
        
        return {
            "message": f"File '{file.filename}' uploaded successfully",
            "id": training_data["_id"],
            "text_length": len(text_content),
            "chunks_created": len(texts) if 'texts' in locals() else 0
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
async def get_training_data(limit: int = 10, text_type: Optional[str] = None):
    """Get list of uploaded training data"""
    try:
        query = {}
        if text_type:
            query["text_type"] = text_type
            
        data = list(training_data_collection.find(query, {
            "_id": 1,
            "text_type": 1,
            "source": 1,
            "filename": 1,
            "file_size": 1,
            "uploaded_at": 1
        }).limit(limit).sort("uploaded_at", -1))
        
        # Add human-readable file sizes
        for item in data:
            if "file_size" in item:
                size = item["file_size"]
                if size < 1024:
                    item["file_size_display"] = f"{size} bytes"
                elif size < 1048576:
                    item["file_size_display"] = f"{size/1024:.1f} KB"
                else:
                    item["file_size_display"] = f"{size/1048576:.1f} MB"
        
        return {"training_data": data}
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/api/training-data/{data_id}")
async def delete_training_data(data_id: str):
    """Delete a training data entry"""
    try:
        result = training_data_collection.delete_one({"_id": data_id})
        if result.deleted_count == 0:
            raise HTTPException(status_code=404, detail="Training data not found")
        
        return {"message": "Training data deleted successfully"}
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/stats")
async def get_stats():
    """Get platform statistics"""
    try:
        stats = {
            "total_training_files": training_data_collection.count_documents({}),
            "total_queries": queries_collection.count_documents({}),
            "training_data_by_type": {},
            "total_text_size": 0
        }
        
        # Get counts by type
        pipeline = [
            {"$group": {
                "_id": "$text_type",
                "count": {"$sum": 1},
                "total_size": {"$sum": "$file_size"}
            }}
        ]
        
        type_stats = list(training_data_collection.aggregate(pipeline))
        for stat in type_stats:
            stats["training_data_by_type"][stat["_id"]] = {
                "count": stat["count"],
                "total_size": stat.get("total_size", 0)
            }
            stats["total_text_size"] += stat.get("total_size", 0)
        
        return stats
    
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


