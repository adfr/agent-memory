# Memory Agent MCP Server

A Model Context Protocol (MCP) server that provides intelligent memory management capabilities using the complete MCP stack: mem0 + Pinecone (vector) + Neo4j (graph) + OpenAI.

## Features

- **Complete MCP Stack**: Integrated Pinecone vector storage, Neo4j graph database, and OpenAI embeddings/LLM
- **Persistent Memory**: Store and retrieve memories across sessions with semantic search
- **Intelligent Responses**: GPT-4o-mini powered contextual responses based on stored memories
- **Graph Relationships**: Neo4j stores complex relationships between memories
- **Vector Search**: Semantic similarity search using OpenAI embeddings
- **MCP Integration**: Standard MCP server implementation for Claude Desktop
- **Working Examples**: Ready-to-use chatbot examples demonstrating full functionality

## Quick Start

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd memory-agent-mcp
   ```

2. **Install dependencies**:
   ```bash
   pip install -e .
   ```

3. **Set up environment variables** (copy `.env.example` to `.env`):
   ```bash
   cp .env.example .env
   # Edit .env with your API keys and configuration
   ```

4. **Try the Smart Memory Bot**:
   ```bash
   cd examples
   python simple-mcp-chatbot.py
   ```

## Configuration

Complete MCP stack configuration in `.env`:

```env
# Pinecone Vector Database
PINECONE_API_KEY=your_pinecone_api_key
PINECONE_INDEX_NAME=memory-agent
PINECONE_ENVIRONMENT=us-east-1

# Neo4j Graph Database  
NEO4J_URI=your_neo4j_uri
NEO4J_USER=your_neo4j_username
NEO4J_PASSWORD=your_neo4j_password

# OpenAI (LLM + Embeddings)
OPENAI_API_KEY=your_openai_api_key
```

## Examples

### Smart Memory Bot
```bash
cd examples
python simple-mcp-chatbot.py
```

An intelligent chatbot that:
- Stores all conversations automatically
- Uses vector search to find relevant memories
- Generates personalized responses with GPT-4o-mini
- Maintains conversation context across sessions

### Test Suite
```bash
cd examples  
python test-simple-chatbot.py
```

Automated tests demonstrating:
- Memory storage and retrieval
- Semantic search functionality
- Complete MCP stack integration

## MCP Server Usage

Run the MCP server:
```bash
memory-agent-mcp
```

### MCP Tools Available

- `add_memory`: Store a new memory with metadata
- `search_memories`: Semantic search using vector similarity
- `get_memory`: Retrieve specific memory by ID
- `update_memory`: Update existing memory
- `delete_memory`: Remove a memory
- `list_memories`: List all user memories

### Claude Desktop Integration

Add to your Claude Desktop MCP settings:

```json
{
  "mcpServers": {
    "memory-agent": {
      "command": "memory-agent-mcp",
      "env": {
        "PINECONE_API_KEY": "your_pinecone_api_key",
        "PINECONE_INDEX_NAME": "memory-agent", 
        "PINECONE_ENVIRONMENT": "us-east-1",
        "NEO4J_URI": "your_neo4j_uri",
        "NEO4J_USER": "your_neo4j_user",
        "NEO4J_PASSWORD": "your_neo4j_password",
        "OPENAI_API_KEY": "your_openai_api_key"
      }
    }
  }
}
```

## Architecture

```
User Input → Memory Search → Context Assembly → GPT-4o-mini → Response
     ↓              ↑               ↑                
Memory Storage    Pinecone      Neo4j
     ↓           (Vector DB)   (Graph DB)
  OpenAI 
 Embeddings
```

**Core Components:**
- **mem0**: Memory management and optimization
- **Pinecone**: Vector database for semantic similarity
- **Neo4j**: Graph database for relationship storage
- **OpenAI**: GPT-4o-mini (LLM) + text-embedding-3-small (embeddings)

## Development

Run tests:
```bash
pytest tests/
```

## Dependencies

Key dependencies (see `pyproject.toml` for full list):
- `mcp>=0.1.0` - Model Context Protocol
- `mem0ai>=0.1.116` - Memory management
- `pinecone-client>=3.0.0,<4.0.0` - Vector database
- `langchain-neo4j>=0.0.5` - Graph database integration  
- `openai>=1.0.0` - LLM and embeddings
- `numpy>=1.21.5,<2.0` - Numerical computations

## License

MIT License