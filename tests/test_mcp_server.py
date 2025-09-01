#!/usr/bin/env python3
"""
Test the MCP server functionality
"""

import pytest
import asyncio
import json
from unittest.mock import AsyncMock, MagicMock, patch
import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.server import server, handle_call_tool, handle_list_tools, initialize_memory_manager
import src.server as server_module
from src.config import get_config
import mcp.types as types


@pytest.fixture
def mock_config():
    """Mock configuration for testing"""
    return {
        "pinecone": {
            "api_key": "test_key",
            "index_name": "test_index", 
            "environment": "test_env"
        },
        "neo4j": {
            "uri": "bolt://localhost:7687",
            "user": "neo4j",
            "password": "test_password"
        },
        "openai": {
            "api_key": "test_openai_key"
        }
    }


@pytest.fixture
def mock_memory_manager():
    """Mock memory manager for testing"""
    manager = AsyncMock()
    manager.add_memory.return_value = "test_memory_id_123"
    manager.search_memories.return_value = [
        {"id": "mem_1", "content": "Test memory 1", "metadata": {}},
        {"id": "mem_2", "content": "Test memory 2", "metadata": {}}
    ]
    manager.get_user_memories.return_value = [
        {"id": "mem_1", "content": "User memory 1", "metadata": {}},
        {"id": "mem_2", "content": "User memory 2", "metadata": {}}
    ]
    manager.delete_memory.return_value = True
    manager.update_memory.return_value = True
    manager.cleanup_old_memories.return_value = 5
    manager.get_memory_stats.return_value = {
        "total_memories": 10,
        "oldest_memory": "2024-01-01",
        "newest_memory": "2024-01-15"
    }
    
    # Mock analyze_memory_decision
    decision_mock = MagicMock()
    decision_mock.action = "add"
    decision_mock.reason = "New information detected"
    decision_mock.memory_id = None
    decision_mock.updated_content = None
    decision_mock.updated_metadata = None
    manager.analyze_memory_decision.return_value = decision_mock
    
    return manager


class TestMCPServer:
    """Test MCP server functionality"""
    
    @pytest.mark.asyncio
    async def test_list_tools(self):
        """Test that all expected tools are listed"""
        tools = await handle_list_tools()
        
        expected_tools = {
            "add_memory", "search_memories", "analyze_memory", "get_memories",
            "delete_memory", "update_memory", "cleanup_memories", "get_memory_stats"
        }
        
        tool_names = {tool.name for tool in tools}
        assert tool_names == expected_tools
        
        # Check that each tool has proper schema
        for tool in tools:
            assert tool.name
            assert tool.description
            assert tool.inputSchema
            assert "type" in tool.inputSchema
            assert "properties" in tool.inputSchema
            assert "required" in tool.inputSchema


class TestMCPToolCalls:
    """Test MCP tool call handlers"""
    
    @pytest.mark.asyncio
    async def test_add_memory_tool(self, mock_memory_manager):
        """Test add_memory tool"""
        server_module.memory_manager = mock_memory_manager
        
        result = await handle_call_tool("add_memory", {
            "user_id": "test_user",
            "content": "Test memory content",
            "metadata": {"type": "test"}
        })
        
        assert len(result) == 1
        assert isinstance(result[0], types.TextContent)
        assert "test_memory_id_123" in result[0].text
        
        # Verify the mock was called correctly
        mock_memory_manager.add_memory.assert_called_once_with(
            user_id="test_user",
            content="Test memory content", 
            metadata={"type": "test"}
        )
    
    @pytest.mark.asyncio
    async def test_search_memories_tool(self, mock_memory_manager):
        """Test search_memories tool"""
        server_module.memory_manager = mock_memory_manager
        
        result = await handle_call_tool("search_memories", {
            "user_id": "test_user",
            "query": "test query",
            "limit": 5
        })
        
        assert len(result) == 1
        assert isinstance(result[0], types.TextContent)
        
        mock_memory_manager.search_memories.assert_called_once_with(
            user_id="test_user",
            query="test query",
            limit=5
        )
    
    @pytest.mark.asyncio
    async def test_analyze_memory_tool_add_action(self, mock_memory_manager):
        """Test analyze_memory tool with add action"""
        server_module.memory_manager = mock_memory_manager
        
        result = await handle_call_tool("analyze_memory", {
            "user_id": "test_user",
            "content": "New information to analyze",
            "context": {"conversation_id": "conv_123"}
        })
        
        assert len(result) == 1
        assert isinstance(result[0], types.TextContent)
        assert "add" in result[0].text
        assert "New information detected" in result[0].text
        
        # Verify analyze was called
        mock_memory_manager.analyze_memory_decision.assert_called_once_with(
            user_id="test_user",
            new_content="New information to analyze",
            context={"conversation_id": "conv_123"}
        )
        
        # Verify add_memory was called after decision
        mock_memory_manager.add_memory.assert_called_once_with(
            user_id="test_user",
            content="New information to analyze",
            metadata={"conversation_id": "conv_123"}
        )
    
    @pytest.mark.asyncio
    async def test_get_memories_tool(self, mock_memory_manager):
        """Test get_memories tool"""
        server_module.memory_manager = mock_memory_manager
        
        result = await handle_call_tool("get_memories", {
            "user_id": "test_user",
            "limit": 50
        })
        
        assert len(result) == 1
        assert isinstance(result[0], types.TextContent)
        
        mock_memory_manager.get_user_memories.assert_called_once_with(
            user_id="test_user",
            limit=50
        )
    
    @pytest.mark.asyncio
    async def test_delete_memory_tool(self, mock_memory_manager):
        """Test delete_memory tool"""
        server_module.memory_manager = mock_memory_manager
        
        result = await handle_call_tool("delete_memory", {
            "memory_id": "mem_123"
        })
        
        assert len(result) == 1
        assert isinstance(result[0], types.TextContent)
        assert "mem_123 deleted" in result[0].text
        
        mock_memory_manager.delete_memory.assert_called_once_with("mem_123")
    
    @pytest.mark.asyncio
    async def test_update_memory_tool(self, mock_memory_manager):
        """Test update_memory tool"""
        server_module.memory_manager = mock_memory_manager
        
        result = await handle_call_tool("update_memory", {
            "memory_id": "mem_123",
            "content": "Updated content",
            "metadata": {"updated": True}
        })
        
        assert len(result) == 1
        assert isinstance(result[0], types.TextContent)
        assert "mem_123 updated" in result[0].text
        
        mock_memory_manager.update_memory.assert_called_once_with(
            memory_id="mem_123",
            content="Updated content",
            metadata={"updated": True}
        )
    
    @pytest.mark.asyncio
    async def test_cleanup_memories_tool(self, mock_memory_manager):
        """Test cleanup_memories tool"""
        server_module.memory_manager = mock_memory_manager
        
        result = await handle_call_tool("cleanup_memories", {
            "user_id": "test_user"
        })
        
        assert len(result) == 1
        assert isinstance(result[0], types.TextContent)
        assert "Cleaned up 5 old memories" in result[0].text
        
        mock_memory_manager.cleanup_old_memories.assert_called_once_with("test_user")
    
    @pytest.mark.asyncio
    async def test_get_memory_stats_tool(self, mock_memory_manager):
        """Test get_memory_stats tool"""
        server_module.memory_manager = mock_memory_manager
        
        result = await handle_call_tool("get_memory_stats", {
            "user_id": "test_user"
        })
        
        assert len(result) == 1
        assert isinstance(result[0], types.TextContent)
        
        mock_memory_manager.get_memory_stats.assert_called_once_with("test_user")
    
    @pytest.mark.asyncio
    async def test_unknown_tool(self, mock_memory_manager):
        """Test calling an unknown tool"""
        server_module.memory_manager = mock_memory_manager
        
        result = await handle_call_tool("unknown_tool", {})
        
        assert len(result) == 1
        assert isinstance(result[0], types.TextContent)
        assert "Unknown tool: unknown_tool" in result[0].text
    
    @pytest.mark.asyncio
    async def test_tool_call_without_memory_manager(self):
        """Test tool call when memory manager is not initialized"""
        server_module.memory_manager = None
        
        result = await handle_call_tool("add_memory", {
            "user_id": "test_user",
            "content": "test"
        })
        
        assert len(result) == 1
        assert isinstance(result[0], types.TextContent)
        assert "Memory manager not initialized" in result[0].text
    
    @pytest.mark.asyncio
    async def test_tool_call_error_handling(self, mock_memory_manager):
        """Test error handling in tool calls"""
        server_module.memory_manager = mock_memory_manager
        
        # Make add_memory raise an exception
        mock_memory_manager.add_memory.side_effect = Exception("Test error")
        
        result = await handle_call_tool("add_memory", {
            "user_id": "test_user",
            "content": "test"
        })
        
        assert len(result) == 1
        assert isinstance(result[0], types.TextContent)
        assert "Error: Test error" in result[0].text


class TestMCPIntegration:
    """Test complete MCP integration scenarios"""
    
    @pytest.mark.asyncio
    @patch('src.server.get_config')
    @patch('src.server.MemoryManager')
    async def test_memory_manager_initialization(self, mock_manager_class, mock_get_config, mock_config):
        """Test memory manager initialization"""
        mock_get_config.return_value = mock_config
        mock_manager_instance = AsyncMock()
        mock_manager_class.return_value = mock_manager_instance
        
        await initialize_memory_manager()
        
        mock_get_config.assert_called_once()
        mock_manager_class.assert_called_once_with(mock_config)


if __name__ == "__main__":
    pytest.main([__file__])