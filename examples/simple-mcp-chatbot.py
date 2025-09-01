#!/usr/bin/env python3
"""
Smart Memory Bot
A simple chatbot that uses MCP memory and OpenAI to provide intelligent responses
"""

import os
from datetime import datetime
from dotenv import load_dotenv
from openai import OpenAI
from mem0 import Memory

load_dotenv()


class SimpleMemoryChatbot:
    """A chatbot that uses MCP memory and OpenAI for intelligent responses"""
    
    def __init__(self, user_id: str = "chatbot_user"):
        self.user_id = user_id
        
        # Initialize OpenAI client
        self.openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        
        # Complete MCP memory configuration - Pinecone + Neo4j + OpenAI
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
            "graph_store": {
                "provider": "neo4j",
                "config": {
                    "url": os.getenv("NEO4J_URI"),
                    "username": os.getenv("NEO4J_USER"),
                    "password": os.getenv("NEO4J_PASSWORD")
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
        
        self.memory = Memory.from_config(config_dict=config)
        print(f"🤖 Smart Memory Bot initialized for user: {user_id}")
        print("   Using complete MCP stack: Pinecone (vector) + Neo4j (graph) + OpenAI")
    
    def chat(self, message: str) -> str:
        """Process a message and return an intelligent response"""
        
        # 1. Search for relevant memories
        memories = self.memory.search(query=message, user_id=self.user_id, limit=5)
        
        # Handle memory format
        if isinstance(memories, dict) and 'results' in memories:
            memories = memories['results']
        
        # Extract memory content
        memory_context = ""
        if memories:
            memory_texts = []
            for mem in memories:
                if isinstance(mem, dict):
                    content = mem.get('memory', mem.get('content', ''))
                else:
                    content = str(mem)
                if content:
                    memory_texts.append(content)
            
            if memory_texts:
                memory_context = "Previous memories about the user:\n" + "\n".join(f"- {text}" for text in memory_texts)
        
        # 2. Generate intelligent response using OpenAI
        response = self._generate_intelligent_response(message, memory_context)
        
        # 3. Store the current message in memory
        self.memory.add(message, user_id=self.user_id, metadata={
            "timestamp": datetime.now().isoformat(),
            "type": "user_message"
        })
        
        print(f"💾 Stored: {message[:50]}...")
        
        return response
    
    def _generate_intelligent_response(self, user_message: str, memory_context: str) -> str:
        """Use OpenAI to generate an intelligent response based on message and memories"""
        
        system_prompt = """You are a helpful assistant with access to memories about the user. 
Use the memories to provide personalized and contextual responses.

Guidelines:
- If you have relevant memories, use them to give personalized responses
- If you don't have relevant memories, respond helpfully but mention you're learning about them
- Be conversational and friendly
- Keep responses concise but helpful"""
        
        messages = [
            {"role": "system", "content": system_prompt}
        ]
        
        if memory_context:
            messages.append({"role": "system", "content": memory_context})
        
        messages.append({"role": "user", "content": user_message})
        
        try:
            response = self.openai_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=messages,
                max_tokens=2000,
                temperature=0.7
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"I'm having trouble thinking right now. Error: {str(e)}"
    
    def show_all_memories(self):
        """Display all memories for the user"""
        memories = self.memory.get_all(user_id=self.user_id, limit=100)
        
        # Handle response format
        if isinstance(memories, dict) and 'results' in memories:
            memories = memories['results']
        
        print(f"\n📚 Memories for {self.user_id}:")
        if not memories:
            print("  No memories yet!")
            return
        
        for i, memory in enumerate(memories, 1):
            if isinstance(memory, dict):
                content = memory.get('memory', memory.get('content', str(memory)))
            else:
                content = str(memory)
            print(f"  {i}. {content}")
    
    def clear_memories(self):
        """Clear all memories for the user"""
        memories = self.memory.get_all(user_id=self.user_id)
        
        # Handle response format
        if isinstance(memories, dict) and 'results' in memories:
            memories = memories['results']
        
        deleted = 0
        for memory in memories:
            try:
                if isinstance(memory, dict) and 'id' in memory:
                    self.memory.delete(memory_id=memory['id'])
                    deleted += 1
            except:
                pass
        
        print(f"🗑️ Cleared {deleted} memories")


def main():
    """Main function"""
    
    print("=" * 60)
    print("🧠 SMART MEMORY BOT")
    print("=" * 60)
    print("\nI'm an AI assistant with persistent memory!")
    print("I'll remember our conversations and use them to help you better.")
    print("\nCommands:")
    print("  /memories - Show what I remember about you")
    print("  /clear - Clear my memory")
    print("  /quit - Exit")
    print("=" * 60)
    
    # Get user ID
    user_id = input("\nWhat's your name? ").strip() or "anonymous"
    
    # Create chatbot
    chatbot = SimpleMemoryChatbot(user_id)
    
    print(f"\n👋 Hello {user_id}! Let's chat!\n")
    
    try:
        while True:
            # Get input
            user_input = input("👤 You: ").strip()
            
            if not user_input:
                continue
            
            # Check commands
            if user_input.lower() == '/quit':
                print("👋 Goodbye!")
                break
            
            if user_input.lower() == '/memories':
                chatbot.show_all_memories()
                continue
            
            if user_input.lower() == '/clear':
                chatbot.clear_memories()
                continue
            
            # Get intelligent response
            response = chatbot.chat(user_input)
            print(f"🤖 Bot: {response}")
    
    except KeyboardInterrupt:
        print("\n👋 Goodbye!")


if __name__ == "__main__":
    main()