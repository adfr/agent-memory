"""
Pytest configuration and shared fixtures for memory-agent-mcp tests
"""

import pytest
import os
import sys
from unittest.mock import AsyncMock, MagicMock, patch

# Add src to path for all tests
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))


@pytest.fixture(scope="session")
def mock_config():
    """Mock configuration that can be used across test sessions"""
    return {
        "pinecone": {
            "api_key": "test_pinecone_key",
            "index_name": "test_memory_index",
            "environment": "test_env"
        },
        "neo4j": {
            "uri": "bolt://localhost:7687",
            "user": "test_user",
            "password": "test_password"
        },
        "openai": {
            "api_key": "test_openai_key"
        }
    }


@pytest.fixture
def mock_memory_manager():
    """Create a mock memory manager with all expected methods"""
    manager = AsyncMock()
    
    # Configure return values
    manager.add_memory.return_value = "test_memory_id_123"
    manager.search_memories.return_value = [
        {"id": "mem_1", "content": "Test memory 1", "metadata": {"score": 0.9}},
        {"id": "mem_2", "content": "Test memory 2", "metadata": {"score": 0.8}}
    ]
    manager.get_user_memories.return_value = [
        {"id": "mem_1", "content": "User memory 1", "metadata": {"created": "2024-01-01"}},
        {"id": "mem_2", "content": "User memory 2", "metadata": {"created": "2024-01-02"}}
    ]
    manager.delete_memory.return_value = True
    manager.update_memory.return_value = True
    manager.cleanup_old_memories.return_value = 5
    manager.get_memory_stats.return_value = {
        "total_memories": 10,
        "oldest_memory": "2024-01-01T00:00:00Z",
        "newest_memory": "2024-01-15T12:00:00Z",
        "average_score": 0.75
    }
    
    # Configure analyze_memory_decision
    decision_mock = MagicMock()
    decision_mock.action = "add"
    decision_mock.reason = "New information detected"
    decision_mock.memory_id = None
    decision_mock.updated_content = None
    decision_mock.updated_metadata = None
    manager.analyze_memory_decision.return_value = decision_mock
    
    return manager


@pytest.fixture(autouse=True)
def clean_environment():
    """Clean up environment variables and global state before each test"""
    # Store original values
    original_env = os.environ.copy()
    
    # Set test environment variables
    test_env = {
        "PINECONE_API_KEY": "test_key",
        "PINECONE_INDEX_NAME": "test_index",
        "PINECONE_ENVIRONMENT": "test_env",
        "NEO4J_URI": "bolt://localhost:7687",
        "NEO4J_USER": "test_user",
        "NEO4J_PASSWORD": "test_password",
        "OPENAI_API_KEY": "test_openai_key"
    }
    
    for key, value in test_env.items():
        os.environ[key] = value
    
    yield
    
    # Restore original environment
    os.environ.clear()
    os.environ.update(original_env)


@pytest.fixture
def temp_directory(tmp_path):
    """Provide a temporary directory for tests that need to write files"""
    return tmp_path


# Add any additional fixtures or configuration here as needed