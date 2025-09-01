#!/usr/bin/env python3
"""
Test the simple chatbot with memory
"""

import asyncio
import os
import sys
from dotenv import load_dotenv

# Add parent directory to path  
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from mem0 import Memory

load_dotenv()


async def test_chatbot():
    """Test the chatbot functionality"""
    
    print("🧪 Testing Simple Chatbot with Memory")
    print("=" * 60)
    
    # Configure mem0
    config = {
        "vector_store": {
            "provider": "pinecone",
            "config": {
                "api_key": os.getenv("PINECONE_API_KEY"),
                "collection_name": os.getenv("PINECONE_INDEX_NAME", "memory-agent"),
                "serverless_config": {
                    "cloud": "aws",
                    "region": os.getenv("PINECONE_ENVIRONMENT", "us-east-1")
                }
            }
        },
        "llm": {
            "provider": "openai",
            "config": {
                "api_key": os.getenv("OPENAI_API_KEY"),
                "model": "gpt-4o-mini"
            }
        },
        "embedder": {
            "provider": "openai",
            "config": {
                "api_key": os.getenv("OPENAI_API_KEY"),
                "model": "text-embedding-3-small"
            }
        }
    }
    
    # Create memory instance
    memory = Memory.from_config(config_dict=config)
    user_id = "test_chatbot_user"
    
    print(f"✅ Memory system initialized for user: {user_id}\n")
    
    # Test conversations
    test_messages = [
        "My name is Alice",
        "My favorite color is purple",
        "I have a cat named Whiskers",
        "I love pizza",
        "What's my name?",
        "What's my favorite color?",
        "Tell me about my pet",
        "What food do I like?"
    ]
    
    print("📝 Storing information:")
    print("-" * 40)
    
    # Store the first 4 messages
    for message in test_messages[:4]:
        result = memory.add(message, user_id=user_id, metadata={
            "type": "user_info"
        })
        print(f"💾 Stored: {message}")
        print(f"   Result: {result}")
    
    print("\n💭 Testing memory recall:")
    print("-" * 40)
    
    # Test recall with the last 4 messages
    for question in test_messages[4:]:
        print(f"\n❓ Question: {question}")
        
        # Search for relevant memories
        results = memory.search(query=question, user_id=user_id, limit=3)
        
        # Handle new response format
        if isinstance(results, dict) and 'results' in results:
            results = results['results']
        
        if results and isinstance(results, list):
            print("   📚 Found memories:")
            for i, result in enumerate(results, 1):
                if isinstance(result, str):
                    print(f"      {i}. {result}")
                elif isinstance(result, dict):
                    content = result.get('memory', result.get('content', str(result)))
                    print(f"      {i}. {content}")
        else:
            print("   ❌ No relevant memories found")
    
    # Show all memories - handle the new response format
    print("\n\n📚 All stored memories:")
    print("-" * 40)
    
    all_memories = memory.get_all(user_id=user_id)
    
    # Check if it's the new format with 'results' key
    if isinstance(all_memories, dict) and 'results' in all_memories:
        memories_list = all_memories['results']
    elif isinstance(all_memories, list):
        memories_list = all_memories
    else:
        memories_list = []
    
    if memories_list:
        for i, mem in enumerate(memories_list, 1):
            if isinstance(mem, dict):
                content = mem.get('memory', mem.get('content', str(mem)))
            else:
                content = str(mem)
            print(f"{i}. {content}")
    else:
        print("No memories found")
    
    # Get memory stats
    print("\n📊 Memory Statistics:")
    print("-" * 40)
    print(f"Total memories: {len(memories_list)}")
    
    print("\n✅ Test complete!")


if __name__ == "__main__":
    asyncio.run(test_chatbot())