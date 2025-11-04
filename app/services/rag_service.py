# app/services/rag_service.py
from typing import List, Tuple, Union
import numpy as np
import openai
from openai import AsyncOpenAI
import os
from app.services.embedding_service import EmbeddingService
from app.db.supabase_vector_store import VectorStore
from app.services.storage_service import StorageService
from app.utils.logger import get_logger, log_function_call, log_function_result, log_error

OPENAI_CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o")  # or gpt-4o-mini etc.

class RAGService:
    def __init__(self, db_session, emb_service: EmbeddingService, api_key: str = None):
        self.logger = get_logger(__name__)
        self.db = db_session
        self.emb = emb_service
        self.storage = StorageService(db_session)
        
        # Determine which vector store to use
        self.vs = VectorStore(db_session, emb_service)
        self.logger.info("Using Supabase vector store")
        self.conversation_context_size: int = os.getenv("CONVERSATION_CONTEXT_SIZE", 20)

        # Initialize async OpenAI client
        if api_key:
            self.openai_client = AsyncOpenAI(api_key=api_key)
        else:
            # assumes environment variable OPENAI_API_KEY is set
            self.openai_client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        
        # Keep sync client for backward compatibility if needed
        if api_key:
            openai.api_key = api_key
        else:
            openai.api_key = os.getenv("OPENAI_API_KEY")
        
        self.logger.info("RAGService initialized", extra={
            "has_api_key": bool(api_key or os.getenv("OPENAI_API_KEY")),
            "chat_model": OPENAI_CHAT_MODEL,
            "vector_store_type": "supabase"
        })

    def retrieve(self, query: str, top_k: int = 5):
        log_function_call(self.logger, "retrieve", query=query, top_k=top_k)
        
        try:
            q_vec = np.array(self.emb.embed([query])[0], dtype=np.float32)
            self.logger.debug("Generated query embedding", extra={"embedding_dim": len(q_vec)})
            
            sim_results = self.vs.similarity_search(q_vec, top_k=top_k)
            self.logger.debug("Performed similarity search", extra={"results_count": len(sim_results)})
            
            chunk_ids = [r[0] for r in sim_results]
            chunks = self.storage.get_chunks_by_ids(chunk_ids)
            
            # keep order
            id2chunk = {str(c.id): c for c in chunks}
            ordered = [id2chunk[i] for i in chunk_ids if i in id2chunk]
            
            log_function_result(self.logger, "retrieve", result=ordered, 
                              chunks_found=len(ordered), similarity_scores=[float(r[1]) for r in sim_results])
            return ordered, sim_results
            
        except Exception as e:
            log_error(self.logger, e, {"query": query, "top_k": top_k})
            raise

    async def generate_answer(self, query: str, context_chunks: List, conversation_messages: List = None, temperature: float = 0.7):
        log_function_call(self.logger, "generate_answer", 
                         query=query, context_chunks_count=len(context_chunks), 
                         conversation_messages_count=len(conversation_messages) if conversation_messages else 0,
                         temperature=temperature)
        
        try:
            # Build prompt: system + context + user
            context_texts = []
            for c in context_chunks:
                # TODO: Add metadata of the chunk into answer
                src = f"[doc:{c.document_id}#chunk:{c.id}]"
                snippet = c.text.strip()
                context_texts.append(f"{src}\n{snippet}\n")
            context_block = "\n\n---\n\n".join(context_texts)

            self.logger.debug("Built context block", extra={
                "context_length": len(context_block),
                "chunks_used": len(context_chunks)
            })

            # Check if OpenAI API key is available
            if not openai.api_key and not os.getenv("OPENAI_API_KEY"):
                self.logger.warning("No OpenAI API key available, returning mock response")
                # Return a simple response without LLM
                answer = f"Based on the retrieved documents, here are the relevant excerpts:\n\n{context_block}\n\nNote: To get AI-generated responses, please set your OPENAI_API_KEY environment variable."
                # Create a mock response object
                class MockResponse:
                    def __init__(self):
                        self.choices = [type('obj', (object,), {'message': type('obj', (object,), {'content': answer})})()]
                        self.usage = None
                log_function_result(self.logger, "generate_answer", result=answer, mock_response=True)
                return answer, MockResponse()

            # Build conversation history for context
            conversation_history = []
            if conversation_messages:
                for msg in conversation_messages:
                    # Only include user and assistant messages, skip system messages
                    if msg.role in ["user", "assistant"]:
                        conversation_history.append({
                            "role": msg.role,
                            "content": msg.text
                        })

            system_prompt = (
                "You are an assistant that answers questions using only the provided document snippets and conversation history. "
                "When you quote facts, include citations in the form [doc:<doc_id>#chunk:<chunk_id>]. "
                "If the answer is not in the documents, say 'I don't know' and offer to search more documents. "
                "Use the conversation history to provide contextually relevant responses."
            )
            
            # Build the full message list with conversation history
            messages = [{"role": "system", "content": system_prompt}]
            
            # Add conversation history
            messages.extend(conversation_history)
            
            # Add current context and query
            user_prompt = f"Context:\n{context_block}\n\nQuestion: {query}\n\nAnswer concisely and cite sources."
            messages.append({"role": "user", "content": user_prompt})

            self.logger.debug("Calling OpenAI API", extra={
                "model": OPENAI_CHAT_MODEL,
                "temperature": temperature,
                "prompt_length": len(user_prompt),
                "conversation_history_messages": len(conversation_history)
            })

            # Use async OpenAI client
            resp = await self.openai_client.chat.completions.create(model=OPENAI_CHAT_MODEL, messages=messages, temperature=temperature)
            answer = resp.choices[0].message.content
            
            # Log token usage if available
            usage_info = {}
            if hasattr(resp, 'usage') and resp.usage:
                usage_info = {
                    "prompt_tokens": resp.usage.prompt_tokens,
                    "completion_tokens": resp.usage.completion_tokens,
                    "total_tokens": resp.usage.total_tokens
                }
            
            log_function_result(self.logger, "generate_answer", result=answer, 
                              answer_length=len(answer), **usage_info)
            return answer, resp
            
        except Exception as e:
            log_error(self.logger, e, {"query": query, "context_chunks_count": len(context_chunks)})
            raise

    async def ask(self, conversation_id: str, query: str, top_k: int = 5):
        log_function_call(self.logger, "ask", 
                         conversation_id=conversation_id, query=query, top_k=top_k)
        
        try:
            # Get conversation history to include in context
            conversation_messages = self.storage.get_conversation_messages(conversation_id, int(self.conversation_context_size))
            self.logger.debug("Retrieved conversation history", extra={
                "conversation_id": conversation_id,
                "messages_count": len(conversation_messages)
            })
            
            chunks, sims = self.retrieve(query, top_k=top_k)
            answer, resp = await self.generate_answer(query, chunks, conversation_messages)

            self.storage.create_message(conversation_id, "user", query, [])
            self.storage.create_message(conversation_id, "assistant", answer, [str(c.id) for c in chunks])
            
            self.logger.info("Successfully processed RAG query", extra={
                "conversation_id": conversation_id,
                "chunks_retrieved": len(chunks),
                "answer_length": len(answer),
                "conversation_history_messages": len(conversation_messages)
            })
            
            log_function_result(self.logger, "ask", result=answer, 
                              chunks_retrieved=len(chunks), similarity_scores=[float(s[1]) for s in sims])
            return answer, sims, resp
            
        except Exception as e:
            log_error(self.logger, e, {
                "conversation_id": conversation_id, 
                "query": query, 
                "top_k": top_k
            })
            raise
