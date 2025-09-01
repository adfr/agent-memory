# Memory Agent Examples

This folder contains examples of using the complete Memory Agent MCP system.

## Smart Memory Bot (`simple-mcp-chatbot.py`)

An intelligent chatbot that uses the complete MCP memory stack with both Pinecone vector storage and Neo4j graph storage for persistent memory and intelligent responses.

### Features:
- **Complete MCP Stack**: Uses Pinecone (vector) + Neo4j (graph) + OpenAI (LLM/embeddings)
- **Intelligent Responses**: GPT-4o-mini generates contextual responses based on stored memories
- **Semantic Search**: Finds relevant memories using vector similarity
- **Persistent Memory**: All conversations stored automatically with metadata
- **Interactive Commands**: View or clear memories, natural conversation flow

### Usage:

```bash
cd examples
python simple-mcp-chatbot.py
```

### Commands:
- `/memories` - Show all stored memories
- `/clear` - Clear all memories
- `/quit` - Exit the chatbot

### Example conversation:
```
👤 You: My name is Alice and I'm a software engineer
🤖 Bot: Nice to meet you, Alice! It's great to connect with a fellow software engineer. 
         I'll remember this information for our future conversations.

👤 You: I love Python and spicy Thai food
🤖 Bot: That's awesome! Python is such a versatile language, and spicy Thai food 
         has such amazing flavors. I'll remember your preferences.

👤 You: Can you recommend a recipe for me?
🤖 Bot: Based on what I remember about you, since you love spicy Thai food, 
         I'd recommend trying a spicy Thai basil stir-fry! It's got that perfect 
         kick you enjoy and uses fresh ingredients.

👤 You: What programming language should I learn next?
🤖 Bot: Since you already love Python, you might enjoy exploring Go or Rust. 
         Both complement Python well - Go for backend services and Rust for 
         systems programming. What type of projects interest you most?
```

## Test Script (`test-simple-chatbot.py`)

A test script that demonstrates the memory functionality without user interaction.

### Usage:

```bash
cd examples
python test-simple-chatbot.py
```

This will:
1. Store several pieces of information
2. Test memory recall with questions
3. Display all stored memories
4. Show memory statistics

## Requirements

Make sure you have your environment variables set in `.env`:

```env
# Pinecone Configuration
PINECONE_API_KEY=your_pinecone_api_key
PINECONE_INDEX_NAME=memory-agent
PINECONE_ENVIRONMENT=us-east-1

# Neo4j Configuration  
NEO4J_URI=your_neo4j_uri
NEO4J_USER=your_neo4j_username
NEO4J_PASSWORD=your_neo4j_password

# OpenAI Configuration
OPENAI_API_KEY=your_openai_api_key
```

## How It Works

1. **Memory Storage**: Uses mem0 with complete MCP stack:
   - **Pinecone**: Vector database for semantic similarity search
   - **Neo4j**: Graph database for relationship storage
   - **OpenAI Embeddings**: text-embedding-3-small for vector creation

2. **Intelligent Processing**: 
   - **Memory Search**: Finds relevant memories using vector similarity
   - **Context Building**: Assembles relevant memories for context
   - **Response Generation**: GPT-4o-mini creates intelligent, personalized responses

3. **Automatic Operations**:
   - Converts conversations to embeddings automatically
   - Stores memories in both vector and graph databases
   - Searches for contextually relevant information
   - Generates responses based on user's conversation history
   - Maintains relationships between different pieces of information

## Architecture

```
User Input → Memory Search → Context Assembly → GPT-4o-mini → Response
     ↓              ↑               ↑                
Memory Storage    Pinecone      Neo4j
     ↓           (Vector DB)   (Graph DB)
  OpenAI 
 Embeddings
```