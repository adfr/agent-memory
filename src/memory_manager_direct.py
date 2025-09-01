from typing import List, Dict, Any, Optional
from datetime import datetime, timedelta
import asyncio
import logging
import json
import uuid
from pydantic import BaseModel

# Direct database imports
from pinecone import Pinecone
from neo4j import GraphDatabase
from openai import OpenAI

from .config import Config, get_config

logger = logging.getLogger(__name__)


class MemoryEntry(BaseModel):
    id: str
    user_id: str
    content: str
    metadata: Dict[str, Any]
    timestamp: datetime
    relevance_score: float = 1.0
    memory_type: str = "general"
    tags: List[str] = []


class MemoryDecision(BaseModel):
    action: str  # add, update, delete, retain
    reason: str
    confidence: float
    memory_id: Optional[str] = None
    updated_content: Optional[str] = None
    updated_metadata: Optional[Dict[str, Any]] = None


class MemoryManager:
    """Direct implementation using Pinecone and Neo4j without mem0"""
    
    def __init__(self, config: Config):
        self.config = config
        self.openai_client = None
        self.pinecone_client = None
        self.pinecone_index = None
        self.neo4j_driver = None
        
        self._initialize_clients()
    
    def _initialize_clients(self):
        """Initialize direct connections to Pinecone and Neo4j"""
        try:
            # Initialize OpenAI for embeddings
            self.openai_client = OpenAI(api_key=self.config.openai.api_key)
            logger.info("✅ OpenAI client initialized")
            
            # Initialize Pinecone
            self.pinecone_client = Pinecone(api_key=self.config.pinecone.api_key)
            self.pinecone_index = self.pinecone_client.Index(self.config.pinecone.index_name)
            logger.info("✅ Pinecone client initialized")
            
            # Initialize Neo4j
            self.neo4j_driver = GraphDatabase.driver(
                self.config.neo4j.uri,
                auth=(self.config.neo4j.user, self.config.neo4j.password)
            )
            # Test Neo4j connection
            with self.neo4j_driver.session() as session:
                session.run("RETURN 1")
            logger.info("✅ Neo4j driver initialized")
            
        except Exception as e:
            logger.error(f"❌ Failed to initialize database clients: {e}")
            raise
    
    def _get_embedding(self, text: str) -> List[float]:
        """Get embedding for text using OpenAI"""
        try:
            response = self.openai_client.embeddings.create(
                input=text,
                model=self.config.openai.embedding_model
            )
            return response.data[0].embedding
        except Exception as e:
            logger.error(f"Failed to get embedding: {e}")
            raise
    
    async def analyze_memory_decision(self, 
                                    user_id: str,
                                    new_content: str,
                                    context: Dict[str, Any]) -> MemoryDecision:
        """
        Analyze whether to add, update, delete, or retain memories based on new content
        """
        existing_memories = await self.get_user_memories(user_id)
        
        # Basic decision logic - can be enhanced with LLM
        decision = await self._make_memory_decision(
            new_content, existing_memories, context
        )
        
        return decision
    
    async def _make_memory_decision(self,
                                  new_content: str,
                                  existing_memories: List[Dict],
                                  context: Dict[str, Any]) -> MemoryDecision:
        """
        Basic decision logic
        """
        # Check for similar memories using vector search
        similar_memories = await self._find_similar_memories(new_content, existing_memories)
        
        if similar_memories:
            # If very similar, retain
            most_similar = similar_memories[0]
            if most_similar.get('score', 0) > 0.95:
                return MemoryDecision(
                    action="retain",
                    reason="Content is too similar to existing memory",
                    confidence=0.95,
                    memory_id=most_similar.get('id')
                )
            elif most_similar.get('score', 0) > 0.8:
                return MemoryDecision(
                    action="update",
                    reason="Content updates existing memory",
                    confidence=0.8,
                    memory_id=most_similar.get('id'),
                    updated_content=new_content
                )
        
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
        Find memories similar to the given content using vector similarity
        """
        try:
            # Get embedding for the new content
            embedding = self._get_embedding(content)
            
            # Search in Pinecone
            results = self.pinecone_index.query(
                vector=embedding,
                top_k=5,
                include_metadata=True,
                include_values=False
            )
            
            similar = []
            for match in results.matches:
                if match.score > self.config.memory_agent.relevance_threshold:
                    similar.append({
                        'id': match.id,
                        'content': match.metadata.get('content', ''),
                        'score': match.score,
                        'metadata': match.metadata
                    })
            
            return sorted(similar, key=lambda x: x['score'], reverse=True)
            
        except Exception as e:
            logger.error(f"Error finding similar memories: {e}")
            return []
    
    async def add_memory(self, user_id: str, content: str, metadata: Dict[str, Any]) -> str:
        """
        Add a new memory to both Pinecone and Neo4j
        """
        try:
            memory_id = str(uuid.uuid4())
            timestamp = datetime.now()
            
            # Get embedding
            embedding = self._get_embedding(content)
            
            # Store in Pinecone
            vector_metadata = {
                'user_id': user_id,
                'content': content,
                'timestamp': timestamp.isoformat(),
                'memory_type': metadata.get('memory_type', 'general'),
                **metadata
            }
            
            self.pinecone_index.upsert([
                {
                    'id': memory_id,
                    'values': embedding,
                    'metadata': vector_metadata
                }
            ])
            
            # Store in Neo4j
            with self.neo4j_driver.session() as session:
                # Create or get user node
                session.run("""
                    MERGE (u:User {user_id: $user_id})
                    SET u.last_updated = datetime()
                """, user_id=user_id)
                
                # Create memory node and relationship
                session.run("""
                    MATCH (u:User {user_id: $user_id})
                    CREATE (m:Memory {
                        id: $memory_id,
                        content: $content,
                        timestamp: datetime($timestamp),
                        memory_type: $memory_type,
                        metadata: $metadata
                    })
                    CREATE (u)-[:HAS_MEMORY]->(m)
                """, 
                user_id=user_id,
                memory_id=memory_id,
                content=content,
                timestamp=timestamp.isoformat(),
                memory_type=metadata.get('memory_type', 'general'),
                metadata=json.dumps(metadata)
                )
            
            logger.info(f"✅ Added memory {memory_id} for user {user_id}")
            return memory_id
            
        except Exception as e:
            logger.error(f"❌ Failed to add memory: {e}")
            raise
    
    async def update_memory(self, memory_id: str, content: str, metadata: Dict[str, Any]) -> bool:
        """
        Update an existing memory in both databases
        """
        try:
            # Get embedding for new content
            embedding = self._get_embedding(content)
            
            # Update in Pinecone
            # First get existing metadata
            try:
                existing = self.pinecone_index.fetch([memory_id])
                if memory_id in existing.vectors:
                    existing_metadata = existing.vectors[memory_id].metadata
                    # Update metadata
                    updated_metadata = {**existing_metadata, **metadata, 'content': content}
                    
                    self.pinecone_index.upsert([
                        {
                            'id': memory_id,
                            'values': embedding,
                            'metadata': updated_metadata
                        }
                    ])
            except Exception as e:
                logger.error(f"Error updating Pinecone: {e}")
            
            # Update in Neo4j
            with self.neo4j_driver.session() as session:
                result = session.run("""
                    MATCH (m:Memory {id: $memory_id})
                    SET m.content = $content,
                        m.metadata = $metadata,
                        m.last_updated = datetime()
                    RETURN m
                """, 
                memory_id=memory_id,
                content=content,
                metadata=json.dumps(metadata)
                )
                
                if result.single():
                    logger.info(f"✅ Updated memory {memory_id}")
                    return True
                else:
                    logger.warning(f"Memory {memory_id} not found for update")
                    return False
                    
        except Exception as e:
            logger.error(f"❌ Failed to update memory: {e}")
            return False
    
    async def delete_memory(self, memory_id: str) -> bool:
        """
        Delete a memory from both databases
        """
        try:
            # Delete from Pinecone
            self.pinecone_index.delete([memory_id])
            
            # Delete from Neo4j
            with self.neo4j_driver.session() as session:
                result = session.run("""
                    MATCH (m:Memory {id: $memory_id})
                    DETACH DELETE m
                    RETURN count(m) as deleted
                """, memory_id=memory_id)
                
                deleted_count = result.single()["deleted"]
                
            logger.info(f"✅ Deleted memory {memory_id}")
            return deleted_count > 0
            
        except Exception as e:
            logger.error(f"❌ Failed to delete memory: {e}")
            return False
    
    async def get_user_memories(self, user_id: str, limit: int = 100) -> List[Dict]:
        """
        Get all memories for a user from Neo4j
        """
        try:
            with self.neo4j_driver.session() as session:
                result = session.run("""
                    MATCH (u:User {user_id: $user_id})-[:HAS_MEMORY]->(m:Memory)
                    RETURN m
                    ORDER BY m.timestamp DESC
                    LIMIT $limit
                """, user_id=user_id, limit=limit)
                
                memories = []
                for record in result:
                    memory_node = record["m"]
                    memory_dict = dict(memory_node.items())
                    
                    # Parse metadata if it's a JSON string
                    if 'metadata' in memory_dict and isinstance(memory_dict['metadata'], str):
                        try:
                            memory_dict['metadata'] = json.loads(memory_dict['metadata'])
                        except:
                            pass
                    
                    memories.append(memory_dict)
                
                return memories
                
        except Exception as e:
            logger.error(f"❌ Failed to get memories: {e}")
            return []
    
    async def search_memories(self, user_id: str, query: str, limit: int = 10) -> List[Dict]:
        """
        Search memories using vector similarity in Pinecone
        """
        try:
            # Get query embedding
            embedding = self._get_embedding(query)
            
            # Search in Pinecone with user filter
            results = self.pinecone_index.query(
                vector=embedding,
                filter={"user_id": user_id},
                top_k=limit,
                include_metadata=True
            )
            
            memories = []
            for match in results.matches:
                memory_dict = {
                    'id': match.id,
                    'content': match.metadata.get('content', ''),
                    'score': match.score,
                    'timestamp': match.metadata.get('timestamp'),
                    'metadata': match.metadata
                }
                memories.append(memory_dict)
            
            return memories
            
        except Exception as e:
            logger.error(f"❌ Failed to search memories: {e}")
            return []
    
    async def cleanup_old_memories(self, user_id: str) -> int:
        """
        Clean up memories older than retention period
        """
        try:
            cutoff_date = datetime.now() - timedelta(days=self.config.memory_agent.retention_days)
            
            with self.neo4j_driver.session() as session:
                result = session.run("""
                    MATCH (u:User {user_id: $user_id})-[:HAS_MEMORY]->(m:Memory)
                    WHERE m.timestamp < datetime($cutoff_date)
                    RETURN m.id as memory_id
                """, user_id=user_id, cutoff_date=cutoff_date.isoformat())
                
                old_memory_ids = [record["memory_id"] for record in result]
                
                # Delete from both databases
                deleted_count = 0
                for memory_id in old_memory_ids:
                    if await self.delete_memory(memory_id):
                        deleted_count += 1
                
                logger.info(f"✅ Cleaned up {deleted_count} old memories for user {user_id}")
                return deleted_count
                
        except Exception as e:
            logger.error(f"❌ Failed to cleanup memories: {e}")
            return 0
    
    async def get_memory_stats(self, user_id: str) -> Dict[str, Any]:
        """
        Get statistics about a user's memories
        """
        try:
            with self.neo4j_driver.session() as session:
                result = session.run("""
                    MATCH (u:User {user_id: $user_id})-[:HAS_MEMORY]->(m:Memory)
                    RETURN 
                        count(m) as total_memories,
                        collect(distinct m.memory_type) as memory_types,
                        min(m.timestamp) as oldest_memory,
                        max(m.timestamp) as newest_memory
                """, user_id=user_id)
                
                record = result.single()
                if record:
                    # Count recent memories (last 7 days)
                    recent_result = session.run("""
                        MATCH (u:User {user_id: $user_id})-[:HAS_MEMORY]->(m:Memory)
                        WHERE m.timestamp > datetime() - duration('P7D')
                        RETURN count(m) as recent_count
                    """, user_id=user_id)
                    
                    recent_count = recent_result.single()["recent_count"]
                    
                    stats = {
                        "total_memories": record["total_memories"],
                        "memory_types": {mt: 1 for mt in record["memory_types"]} if record["memory_types"] else {},
                        "recent_memories": recent_count,
                        "oldest_memory": record["oldest_memory"].isoformat() if record["oldest_memory"] else None,
                        "newest_memory": record["newest_memory"].isoformat() if record["newest_memory"] else None
                    }
                    
                    return stats
                else:
                    return {"total_memories": 0, "memory_types": {}, "recent_memories": 0}
                    
        except Exception as e:
            logger.error(f"❌ Failed to get memory stats: {e}")
            return {"total_memories": 0, "memory_types": {}, "recent_memories": 0}
    
    def close(self):
        """Close database connections"""
        if self.neo4j_driver:
            self.neo4j_driver.close()
            logger.info("🔌 Neo4j connection closed")