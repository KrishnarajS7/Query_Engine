import os
import json
import re
from fastapi import APIRouter, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from jsonschema import ValidationError

from backend.schemas import QuestionRequest, RAGResponse, RAGTextResponse, ImageResponse

import PyPDF2

from query_engine import RAGQueryEngine  

router = APIRouter()
query_engine =RAGQueryEngine()


def make_serializable(obj):
    """Convert unstructured document elements to serializable dictionaries."""
    from unstructured.documents.elements import Element, CompositeElement
    
    if isinstance(obj, CompositeElement) or isinstance(obj, Element):
        # Convert Element objects to dictionaries with their relevant attributes
        return {
            "element_type": obj.__class__.__name__,
            "text": str(obj),
            "metadata": obj.metadata.to_dict() if hasattr(obj, "metadata") else {}
        }
    elif isinstance(obj, list):
        return [make_serializable(item) for item in obj]
    elif isinstance(obj, dict):
        return {k: make_serializable(v) for k, v in obj.items()}
    else:
        return obj
    
def extract_json(text: str) -> str:
    # Extracts the first valid JSON block from markdown or raw string
    match = re.search(r'{.*}', text, re.DOTALL)
    return match.group(0) if match else text

def get_relevant_images(rag_instance, question, docs_retrieved):
    """
    Get images relevant to the question based on retrieved documents.
    
    Args:
        rag_instance: The MultiModalRAG instance
        question: The user's question
        docs_retrieved: The retrieved documents from the vectorstore
        
    Returns:
        List of base64-encoded images
    """
    relevant_images = []
    
    # Parse docs to separate images from text
    docs_by_type = rag_instance._parse_docs(docs_retrieved)
    
    # Add direct image matches from retrieval
    if docs_by_type["images"]:
        relevant_images.extend(docs_by_type["images"])
    
    # Check if the question explicitly asks for images
    image_keywords = ["image", "picture", "figure", "diagram", "chart", "photo", "illustration", "graph"]
    if any(keyword in question.lower() for keyword in image_keywords):
        # If asking for images but none retrieved, add some images from the document
        if not relevant_images and rag_instance.images:
            # Limit to first 3 images to avoid overwhelming response
            relevant_images.extend(rag_instance.images[:3])
    
    return relevant_images


@router.post("/ask-question/", response_model=RAGResponse)
async def ask_question(request: QuestionRequest):
    try:
        # Get raw docs first to access the retrieved documents
        if request.return_sources or request.return_images:
            raw_result = query_engine.chain_with_sources.invoke(request.question)
            text_response = raw_result["response"]
            
            # Get the retrieved documents
            retrieved_docs = raw_result["context"]["texts"]
            retrieved_raw = [doc for doc in raw_result["context"] if isinstance(doc, str)]
            
            # Get relevant images if requested
            images_data = None
            if request.return_images:
                relevant_images = get_relevant_images(query_engine, request.question, retrieved_raw)
                if relevant_images:
                    images_data = [
                        ImageResponse(data=img) for img in relevant_images
                    ]
            
            # Make context serializable before returning
            serializable_context = make_serializable(raw_result["context"]) if request.return_sources else None
            
            # Update memory with the exchange
            query_engine._save_to_memory(request.question, text_response)
            
            # Prepare the response
            response = RAGResponse(
                text_response=text_response,
                images=images_data,
                sources=serializable_context
            )
            
            return response
        else:
            # Just get the answer without sources or images
            try:
                raw_response = query_engine.chain.invoke(request.question)
                print(raw_response)
                cleaned_json = extract_json(raw_response)

                parsed_json = json.loads(cleaned_json)
                print(parsed_json)
                structured_response = RAGTextResponse(**parsed_json)
                print(structured_response)
            except (json.JSONDecodeError, ValidationError) as e:
                raise HTTPException(status_code=500, detail=str(e))

            return RAGResponse(text_response=structured_response)


            
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/clear-memory/")
async def clear_memory():
    try:
        query_engine.clear_memory()
        return JSONResponse(content={"message": "Conversation memory cleared successfully"})
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/list-images/")
async def list_images():
    try:
        return JSONResponse(content={
            "image_count": len(query_engine.images),
            "image_descriptions": query_engine.image_summaries if hasattr(query_engine, "image_summaries") else []
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

