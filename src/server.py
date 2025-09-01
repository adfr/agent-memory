import asyncio
import logging
from typing import Any, Dict, List, Optional

import mcp.types as types
from mcp.server import NotificationOptions, Server
from mcp.server.models import InitializationOptions

from .config import get_config
from .memory_manager_direct import MemoryManager, MemoryDecision

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global instances
memory_manager: Optional[MemoryManager] = None
server = Server("memory-agent-mcp")


@server.list_resources()
async def handle_list_resources() -> list[types.Resource]:
    """List available resources"""
    return [
        types.Resource(
            uri="memory://stats",
            name="Memory Statistics",
            description="Get memory statistics for a user",
            mimeType="application/json",
        )
    ]


@server.read_resource()
async def handle_read_resource(uri: str) -> str:
    """Read a resource"""
    if uri == "memory://stats":
        # Would need user_id from context
        return '{"message": "Statistics endpoint"}'
    raise ValueError(f"Unknown resource: {uri}")


@server.list_tools()
async def handle_list_tools() -> list[types.Tool]:
    """List available tools"""
    return [
        types.Tool(
            name="add_memory",
            description="Add a new memory for a user",
            inputSchema={
                "type": "object",
                "properties": {
                    "user_id": {"type": "string", "description": "User identifier"},
                    "content": {"type": "string", "description": "Memory content"},
                    "metadata": {"type": "object", "description": "Additional metadata"},
                },
                "required": ["user_id", "content"],
            },
        ),
        types.Tool(
            name="search_memories",
            description="Search user memories",
            inputSchema={
                "type": "object",
                "properties": {
                    "user_id": {"type": "string", "description": "User identifier"},
                    "query": {"type": "string", "description": "Search query"},
                    "limit": {"type": "integer", "description": "Maximum results", "default": 10},
                },
                "required": ["user_id", "query"],
            },
        ),
        types.Tool(
            name="analyze_memory",
            description="Analyze and decide what to do with new information",
            inputSchema={
                "type": "object",
                "properties": {
                    "user_id": {"type": "string", "description": "User identifier"},
                    "content": {"type": "string", "description": "New content to analyze"},
                    "context": {"type": "object", "description": "Additional context"},
                },
                "required": ["user_id", "content"],
            },
        ),
        types.Tool(
            name="get_memories",
            description="Get all memories for a user",
            inputSchema={
                "type": "object",
                "properties": {
                    "user_id": {"type": "string", "description": "User identifier"},
                    "limit": {"type": "integer", "description": "Maximum results", "default": 100},
                },
                "required": ["user_id"],
            },
        ),
        types.Tool(
            name="delete_memory",
            description="Delete a specific memory",
            inputSchema={
                "type": "object",
                "properties": {
                    "memory_id": {"type": "string", "description": "Memory ID to delete"},
                },
                "required": ["memory_id"],
            },
        ),
        types.Tool(
            name="update_memory",
            description="Update an existing memory",
            inputSchema={
                "type": "object",
                "properties": {
                    "memory_id": {"type": "string", "description": "Memory ID to update"},
                    "content": {"type": "string", "description": "New content"},
                    "metadata": {"type": "object", "description": "Updated metadata"},
                },
                "required": ["memory_id", "content"],
            },
        ),
        types.Tool(
            name="cleanup_memories",
            description="Clean up old memories for a user",
            inputSchema={
                "type": "object",
                "properties": {
                    "user_id": {"type": "string", "description": "User identifier"},
                },
                "required": ["user_id"],
            },
        ),
        types.Tool(
            name="get_memory_stats",
            description="Get memory statistics for a user",
            inputSchema={
                "type": "object",
                "properties": {
                    "user_id": {"type": "string", "description": "User identifier"},
                },
                "required": ["user_id"],
            },
        ),
    ]


@server.call_tool()
async def handle_call_tool(
    name: str, arguments: dict[str, Any]
) -> list[types.TextContent | types.ImageContent | types.EmbeddedResource]:
    """Handle tool calls"""
    global memory_manager
    
    if not memory_manager:
        return [types.TextContent(type="text", text="Memory manager not initialized")]
    
    try:
        if name == "add_memory":
            result = await memory_manager.add_memory(
                user_id=arguments["user_id"],
                content=arguments["content"],
                metadata=arguments.get("metadata", {})
            )
            return [types.TextContent(type="text", text=f"Memory added: {result}")]
        
        elif name == "search_memories":
            results = await memory_manager.search_memories(
                user_id=arguments["user_id"],
                query=arguments["query"],
                limit=arguments.get("limit", 10)
            )
            return [types.TextContent(type="text", text=str(results))]
        
        elif name == "analyze_memory":
            decision = await memory_manager.analyze_memory_decision(
                user_id=arguments["user_id"],
                new_content=arguments["content"],
                context=arguments.get("context", {})
            )
            
            # Execute the decision
            if decision.action == "add":
                result = await memory_manager.add_memory(
                    user_id=arguments["user_id"],
                    content=arguments["content"],
                    metadata=arguments.get("context", {})
                )
                return [types.TextContent(
                    type="text", 
                    text=f"Decision: {decision.action} - {decision.reason}. Memory added: {result}"
                )]
            elif decision.action == "update" and decision.memory_id:
                await memory_manager.update_memory(
                    memory_id=decision.memory_id,
                    content=decision.updated_content or arguments["content"],
                    metadata=decision.updated_metadata or {}
                )
                return [types.TextContent(
                    type="text",
                    text=f"Decision: {decision.action} - {decision.reason}. Memory updated: {decision.memory_id}"
                )]
            elif decision.action == "delete" and decision.memory_id:
                await memory_manager.delete_memory(decision.memory_id)
                return [types.TextContent(
                    type="text",
                    text=f"Decision: {decision.action} - {decision.reason}. Memory deleted: {decision.memory_id}"
                )]
            else:
                return [types.TextContent(
                    type="text",
                    text=f"Decision: {decision.action} - {decision.reason}. No action taken."
                )]
        
        elif name == "get_memories":
            memories = await memory_manager.get_user_memories(
                user_id=arguments["user_id"],
                limit=arguments.get("limit", 100)
            )
            return [types.TextContent(type="text", text=str(memories))]
        
        elif name == "delete_memory":
            await memory_manager.delete_memory(arguments["memory_id"])
            return [types.TextContent(type="text", text=f"Memory {arguments['memory_id']} deleted")]
        
        elif name == "update_memory":
            await memory_manager.update_memory(
                memory_id=arguments["memory_id"],
                content=arguments["content"],
                metadata=arguments.get("metadata", {})
            )
            return [types.TextContent(type="text", text=f"Memory {arguments['memory_id']} updated")]
        
        elif name == "cleanup_memories":
            count = await memory_manager.cleanup_old_memories(arguments["user_id"])
            return [types.TextContent(type="text", text=f"Cleaned up {count} old memories")]
        
        elif name == "get_memory_stats":
            stats = await memory_manager.get_memory_stats(arguments["user_id"])
            return [types.TextContent(type="text", text=str(stats))]
        
        else:
            return [types.TextContent(type="text", text=f"Unknown tool: {name}")]
    
    except Exception as e:
        logger.error(f"Error in tool {name}: {str(e)}")
        return [types.TextContent(type="text", text=f"Error: {str(e)}")]


async def initialize_memory_manager():
    """Initialize the memory manager with configuration"""
    global memory_manager
    config = get_config()
    memory_manager = MemoryManager(config)
    logger.info("Memory manager initialized")


async def main():
    """Main entry point"""
    # Initialize memory manager
    await initialize_memory_manager()
    
    # Run the server
    from mcp.server.stdio import stdio_server
    
    async with stdio_server() as (read_stream, write_stream):
        await server.run(
            read_stream,
            write_stream,
            InitializationOptions(
                server_name="memory-agent-mcp",
                server_version="0.1.0",
                capabilities=server.get_capabilities(
                    notification_options=NotificationOptions(),
                    experimental_capabilities={},
                ),
            ),
        )


if __name__ == "__main__":
    asyncio.run(main())