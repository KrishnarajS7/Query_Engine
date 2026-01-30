import os
import uuid
from typing import List, Dict, Any, Union

from langchain_community.embeddings.fastembed import FastEmbedEmbeddings
from langchain.schema.document import Document
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage, AIMessage
from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI
from qdrant_client import QdrantClient
from langchain_qdrant import FastEmbedSparse, QdrantVectorStore, RetrievalMode
from dotenv import load_dotenv
class ConversationHistoryManager:
    """A simple Python-based conversation history manager."""
    
    def __init__(self):
        """Initialize an empty conversation history store."""
        self.conversations = {}  # Dictionary to store conversations by thread_id
    
    def get_history(self, thread_id):
        """
        Retrieve conversation history for a specific thread.
        
        Args:
            thread_id: The unique identifier for the conversation thread
            
        Returns:
            A list of message objects or an empty list if no history exists
        """
        return self.conversations.get(thread_id, [])
    
    def save_exchange(self, thread_id, question, response):
        """
        Save a message exchange to the conversation history.
        
        Args:
            thread_id: The unique identifier for the conversation thread
            question: The human's question/message
            response: The AI's response
            
        Returns:
            The updated list of messages
        """
        # Get existing messages or create a new list
        messages = self.conversations.get(thread_id, [])
        
        # Add new messages
        messages.append(HumanMessage(content=question))
        messages.append(AIMessage(content=response))
        
        # Update the conversation store
        self.conversations[thread_id] = messages
        
        return messages
    
    def clear_history(self, thread_id):
        """
        Clear the conversation history for a specific thread.
        
        Args:
            thread_id: The unique identifier for the conversation thread
        """
        if thread_id in self.conversations:
            self.conversations[thread_id] = []

class RAGQueryEngine:
    """
    A class to query indexed content using RAG techniques.
    """
    
    def __init__(
        self, 
        qdrant_url=None, 
        qdrant_api_key=None, 
        collection_name="my_documents",
        groq_api_key=None,
        google_api_key=None
    ):
        """
        Initialize the RAG query engine.
        
        Args:
            qdrant_url: URL for Qdrant service
            qdrant_api_key: API key for Qdrant
            collection_name: Name of the collection in Qdrant
            groq_api_key: API key for Groq
            google_api_key: API key for Google Generative AI
        """
        load_dotenv()  # Load environment variables from .env file
        google_api_key =  os.getenv("GOOGLE_API_KEY")
        groq_api_key =  os.getenv("GROQ_API_KEY")
        qdrant_url = os.getenv("QDRANT_URL")
        qdrant_api_key = os.getenv("QDRANT_API_KEY")
        # Set API keys
        os.environ["GOOGLE_API_KEY"] = google_api_key
        os.environ["GROQ_API_KEY"] = groq_api_key 
        os.environ["QDRANT_URL"] = qdrant_url
        os.environ["QDRANT_API_KEY"] = qdrant_api_key
        
        # Initialize Qdrant client
        self.qdrant_client = QdrantClient(
            url=qdrant_url ,
            api_key=qdrant_api_key 
        )
        self.collection_name = collection_name
        
        # Create embedding function
        self.embedding_function = FastEmbedEmbeddings(
            # model_name="BAAI/bge-small-en-v1.5",
            model_name="BAAI/bge-large-en-v1.5",
            batch_size=256
        )
        
        # Initialize LLM models
        self.text_llm = ChatGroq(
            temperature=0, 
            model="llama3-70b-8192",
            api_key=groq_api_key,
        )
        self.vision_llm = ChatGoogleGenerativeAI(
            temperature=0,
            model="gemini-2.0-flash",  # Gemini model with multimodal capabilities
            google_api_key=google_api_key,
        )
        
        # Initialize vector store
        self.vectorstore = QdrantVectorStore(
            client=self.qdrant_client,
            collection_name=collection_name,
            embedding=self.embedding_function,
            retrieval_mode=RetrievalMode.HYBRID,
            sparse_embedding=FastEmbedSparse(),
            vector_name="dense",               
            sparse_vector_name="sparse"   
        )
        
        # Initialize memory with history manager
        self.history_manager = ConversationHistoryManager()
        self.thread_id = str(uuid.uuid4())
        
        # Set up RAG chain
        self.setup_chain()
    
    def set_thread_id(self, thread_id=None):
        """
        Set or generate a new thread ID for conversation tracking.
        
        Args:
            thread_id: Optional custom thread ID. If None, generates a new UUID.
            
        Returns:
            The thread ID
        """
        self.thread_id = thread_id if thread_id else str(uuid.uuid4())
        return self.thread_id
    
    def similarity_search(self, query, k=5):
        """
        Perform similarity search on the indexed content
        
        Args:
            query: The query string
            k: Number of results to return
            
        Returns:
            List of retrieved documents
        """
        # Use Qdrant's similarity search
        return self.vectorstore.similarity_search(query, k=k)
    
    def retrieve_content(self, query, k=5):
        """
        Retrieve content based on query using similarity search
        
        Args:
            query: The query string
            k: Number of results to return
            
        Returns:
            Dictionary with texts and images
        """
        # Get results from Qdrant
        search_results = self.similarity_search(query, k)
        
        # For now, we're not retrieving original images because we don't have access to them
        # in this separated class structure
        return {"texts": search_results, "images": []}

    def _get_message_history(self):
        """Retrieve conversation history"""
        return self.history_manager.get_history(self.thread_id)

    def _build_prompt(self, kwargs):
        """Build a prompt with text context, images, and conversation history"""
        docs_by_type = kwargs["context"]
        user_question = kwargs["question"]
        chat_history = kwargs.get("chat_history", [])
        
        # Compile text context
        context_text = ""
        if len(docs_by_type["texts"]) > 0:
            for text_element in docs_by_type["texts"]:
                if hasattr(text_element, 'page_content'):
                    context_text += text_element.page_content + "\n\n"
                else:
                    context_text += str(text_element) + "\n\n"
        
        # Format conversation history
        history_text = ""
        if chat_history:
            for message in chat_history:
                if isinstance(message, HumanMessage):
                    history_text += f"Human: {message.content}\n"
                elif isinstance(message, AIMessage):
                    history_text += f"AI: {message.content}\n"
        
        # Construct prompt with history
        prompt_template = f"""
            Answer the question based only on the following context, which can include text, tables, and images.

            Your response MUST be a single JSON object with the following structure:
            {{
                "answer": "A direct and complete in detail answer based strictly on the provided context",
                "details": {{
                    "key_points": ["List of key information extracted from context"],
                    "source_references": ["Any reference identifiers found in context"]
                }},
                "table_analysis": {{
                    "structure": "Description of table structure or null if no table present",
                    "headers": ["List of table headers or null if no table"],
                    "row_count": "Number of data rows or null if no table",
                    "key_metrics": ["Important metrics extracted from table"],
                    "patterns": ["Patterns or trends observed in tabular data"],
                    "raw_table": {{
                        "columns": ["Column names exactly as presented in the table"],
                        "data": [
                            ["Row 1 values in order of columns"],
                            ["Row 2 values in order of columns"],
                            ["And so on..."]
                        ]
                    }}
                }},
                "comparison": {{
                    "compared_values": ["List of compared items or null if not applicable"],
                    "basis": "On what basis comparison is made or null if not applicable",
                    "result": "Summary of comparison or null if not applicable",
                    "graph_type": "multi_comparison|single_comparison|trend_analysis|null"
                }},
                "visualization": {{
                    "visualizations": [
                        {{
                            "title": "Suitable graph title",
                            "type": "bar|line|pie|scatter|stacked_bar|radar|bubble|heatmap|table",
                            "x_axis": ["List of labels or categories"],
                            "y_axis": ["List of corresponding values"],
                            "data_labels": ["Optional labels for data points"],
                            "y_series": [
                                {{"name": "Series name", "values": [series values]}},
                                {{"name": "Series name", "values": [series values]}}
                            ],
                            "table_data": {{
                                "headers": ["Column headers for table visualization"],
                                "rows": [
                                    ["Row 1 values"],
                                    ["Row 2 values"]
                                ]
                            }},
                            "description": "Brief explanation of why this visualization type fits the data"
                        }}
                    ]
                }}
            }}

            Rules:
            - Return ONLY the JSON object, with no additional text before or after.
            - Use the available context to fill all the expected visualization data.
            - Every property must be populated, use null for inapplicable properties.
            - Provide all values exactly as found in the context. Do NOT shorten or paraphrase any values.
            - For tables: preserve exact cell values, maintain row/column relationships, and capture all table content completely.
            - For tables: include the raw_table property with the exact structure and values from the original table.
            - For tabular data: identify patterns, summarize distributions, calculate totals/averages when relevant.
            - Use the conversation history only when relevant.
            - If the answer cannot be determined based on the provided context, set "answer" to "Unable to determine from provided context" and use null for all other fields.
            - Remove all newline characters (`\\n`) and triple quotes (`\"\"\"`) from the JSON output.
            - Ensure the JSON output is compact (no unnecessary whitespace) and properly escaped.
            - Keep the answere dont know if question is not related to the document.
            - If the question is like Can i invest in this fund, politely answere i'm not authorized to answere this question.
            - If there is no context ,jsut say "I'm unable to answere to this question".
            - try to fill all the fields in the JSON object.

           
            Previous conversation:
            {history_text}

            Context:
            {context_text}

            Current question:
            {user_question}
            """
        prompt_content = [{"type": "text", "text": prompt_template}]

        # Add images to prompt if available
        if len(docs_by_type["images"]) > 0:
            for image in docs_by_type["images"]:
                prompt_content.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{image}"},
                    }
                )
        
        return ChatPromptTemplate.from_messages([HumanMessage(content=prompt_content)])

    def setup_chain(self):
        """
        Set up the RAG chain for answering questions with memory
        
        Returns:
            Self for method chaining
        """
        retriever = lambda query: self.retrieve_content(query)
        
        self.chain = (  
            {
                "context": RunnableLambda(retriever),
                "question": RunnablePassthrough(),
                "chat_history": lambda _: self._get_message_history()
            }
            | RunnableLambda(self._build_prompt)
            | self.vision_llm
            | StrOutputParser()
        )
        
        # Chain with sources for debugging
        self.chain_with_sources = {
            "context": RunnableLambda(retriever),
            "question": RunnablePassthrough(),
            "chat_history": lambda _: self._get_message_history()
        } | RunnablePassthrough().assign(
            response=(
                RunnableLambda(self._build_prompt)
                | self.vision_llm
                | StrOutputParser()
            )
        )
        
        return self

    def _save_to_memory(self, question, response):
        """
        Save a message exchange to memory
        
        Args:
            question: The user's question
            response: The AI's response
            
        Returns:
            Updated message history
        """
        return self.history_manager.save_exchange(self.thread_id, question, response)

    def ask(self, question: str, return_sources: bool = False):
        """
        Ask a question to the RAG system.
        
        Args:
            question: The question to ask
            return_sources: Whether to return the sources used for the answer
            
        Returns:
            The answer or a dict with answer and sources
        """
        if return_sources:
            result = self.chain_with_sources.invoke(question)
            # Update memory with the new exchange
            self._save_to_memory(question, result["response"])
            return result
        else:
            response = self.chain.invoke(question)
            # Update memory with the new exchange
            self._save_to_memory(question, response)
            return response
            
    def clear_memory(self):
        """
        Clear the conversation memory
        
        Returns:
            None
        """
        self.history_manager.clear_history(self.thread_id)
        print("Conversation memory has been cleared")

