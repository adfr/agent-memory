from typing import List, Dict, Any, Optional
from datetime import datetime, timedelta
import asyncio
from mem0 import Memory
from pydantic import BaseModel
import logging

from .config import Config, get_config

logger = logging.getLogger(__name__)


class MemoryEntry(BaseModel):
    id: str
    user_id: str
    content: str
    metadata: Dict[str, Any]
    timestamp: datetime
    relevance_score: float = 1.0
    memory_type: str = "general"  # general, entity, relationship, fact, event
    tags: List[str] = []


class MemoryDecision(BaseModel):
    action: str  # add, update, delete, retain
    reason: str
    confidence: float
    memory_id: Optional[str] = None
    updated_content: Optional[str] = None
    updated_metadata: Optional[Dict[str, Any]] = None


class MemoryManager:
    def __init__(self, config: Config):
        self.config = config
        self._initialize_mem0()
        
    def _initialize_mem0(self):
        mem0_config = {
            "graph_store": {
                "provider": "neo4j",
                "config": {
                    "url": self.config.neo4j.uri,
                    "username": self.config.neo4j.user,
                    "password": self.config.neo4j.password
                }
            },
            "vector_store": {
                "provider": "pinecone",
                "config": {
                    "api_key": self.config.pinecone.api_key,
                    "environment": self.config.pinecone.environment,
                    "collection_name": self.config.pinecone.index_name
                }
            },
            "embedder": {
                "provider": "openai",
                "config": {
                    "api_key": self.config.openai.api_key,
                    "model": self.config.openai.embedding_model,
                    "embedding_dims": 1536  # OpenAI text-embedding-3-small dimension
                }
            },
            "llm": {
                "provider": self.config.memory_agent.default_llm_provider,
                "config": self.config.memory_agent.llm_providers[self.config.memory_agent.default_llm_provider]
            }
        }
        
        self.memory = Memory.from_config(config_dict=mem0_config)
    
    async def analyze_memory_decision(self, 
                                    user_id: str,
                                    new_content: str,
                                    context: Dict[str, Any]) -> MemoryDecision:
        """
        Analyze whether to add, update, delete, or retain memories based on new content
        """
        existing_memories = await self.get_user_memories(user_id)
        
        # Use LLM to make decision about memory management
        decision_prompt = f"""
        Given the following context:
        - User ID: {user_id}
        - New Content: {new_content}
        - Existing Memories Count: {len(existing_memories)}
        - Context: {context}
        
        Analyze and decide what to do with the memory:
        1. ADD - If this is new, valuable information
        2. UPDATE - If this modifies existing information
        3. DELETE - If this invalidates old information
        4. RETAIN - If this doesn't require any action
        
        Consider:
        - Relevance and importance
        - Redundancy with existing memories
        - Temporal relevance
        - User preferences
        """
        
        # This would use the configured LLM to make decisions
        # For now, implementing basic logic
        decision = await self._make_memory_decision(
            new_content, existing_memories, context
        )
        
        return decision
    
    async def _make_memory_decision(self,
                                  new_content: str,
                                  existing_memories: List[Dict],
                                  context: Dict[str, Any]) -> MemoryDecision:
        """
        Basic decision logic - to be enhanced with LLM
        """
        # Check for similar memories
        similar_memories = await self._find_similar_memories(
            new_content, existing_memories
        )
        
        if similar_memories:
            # Potential update or duplicate
            most_similar = similar_memories[0]
            if most_similar['similarity'] > 0.9:
                return MemoryDecision(
                    action="retain",
                    reason="Content is too similar to existing memory",
                    confidence=0.95,
                    memory_id=most_similar['id']
                )
            else:
                return MemoryDecision(
                    action="update",
                    reason="Content updates existing memory",
                    confidence=0.8,
                    memory_id=most_similar['id'],
                    updated_content=new_content
                )
        else:
            # New memory
            return MemoryDecision(
                action="add",
                reason="New valuable information",
                confidence=0.9
            )
    
    async def _find_similar_memories(self,
                                   content: str,
                                   memories: List[Dict]) -> List[Dict]:
        """
        Find memories similar to the given content
        """
        # This would use embeddings to find similar memories
        # Placeholder implementation
        similar = []
        for memory in memories:
            # Calculate similarity (placeholder)
            similarity = 0.5  # Would be actual similarity score
            if similarity > self.config.memory_agent.relevance_threshold:
                similar.append({
                    'id': memory.get('id'),
                    'content': memory.get('content'),
                    'similarity': similarity
                })
        
        return sorted(similar, key=lambda x: x['similarity'], reverse=True)
    
    async def add_memory(self, user_id: str, content: str, metadata: Dict[str, Any]) -> str:
        """
        Add a new memory for a user
        """
        result = self.memory.add(
            content,
            user_id=user_id,
            metadata=metadata
        )
        logger.info(f"Added memory for user {user_id}: {result}")
        return result
    
    async def update_memory(self, memory_id: str, content: str, metadata: Dict[str, Any]) -> bool:
        """
        Update an existing memory
        """
        result = self.memory.update(
            memory_id=memory_id,
            data=content,
            metadata=metadata
        )
        logger.info(f"Updated memory {memory_id}")
        return True
    
    async def delete_memory(self, memory_id: str) -> bool:
        """
        Delete a memory
        """
        self.memory.delete(memory_id=memory_id)
        logger.info(f"Deleted memory {memory_id}")
        return True
    
    async def get_user_memories(self, user_id: str, limit: int = 100) -> List[Dict]:
        """
        Get all memories for a user
        """
        memories = self.memory.get_all(
            user_id=user_id,
            limit=limit
        )
        return memories
    
    async def search_memories(self, user_id: str, query: str, limit: int = 10) -> List[Dict]:
        """
        Search memories for a user
        """
        results = self.memory.search(
            query=query,
            user_id=user_id,
            limit=limit
        )
        return results
    
    async def cleanup_old_memories(self, user_id: str) -> int:
        """
        Clean up memories older than retention period
        """
        cutoff_date = datetime.now() - timedelta(days=self.config.memory_agent.retention_days)
        memories = await self.get_user_memories(user_id)
        
        deleted_count = 0
        for memory in memories:
            if memory.get('created_at', datetime.now()) < cutoff_date:
                await self.delete_memory(memory['id'])
                deleted_count += 1
        
        logger.info(f"Cleaned up {deleted_count} old memories for user {user_id}")
        return deleted_count
    
    async def get_memory_stats(self, user_id: str) -> Dict[str, Any]:
        """
        Get statistics about a user's memories
        """
        memories = await self.get_user_memories(user_id)
        
        stats = {
            "total_memories": len(memories),
            "memory_types": {},
            "recent_memories": 0,
            "oldest_memory": None,
            "newest_memory": None
        }
        
        for memory in memories:
            # Count by type
            mem_type = memory.get('metadata', {}).get('type', 'general')
            stats["memory_types"][mem_type] = stats["memory_types"].get(mem_type, 0) + 1
            
            # Count recent (last 7 days)
            created_at = memory.get('created_at', datetime.now())
            if created_at > datetime.now() - timedelta(days=7):
                stats["recent_memories"] += 1
        
        return stats