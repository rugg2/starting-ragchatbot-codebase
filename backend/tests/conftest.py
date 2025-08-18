import pytest
import tempfile
from unittest.mock import Mock, patch
import os
import sys

# Add backend directory to Python path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import Config
from rag_system import RAGSystem


@pytest.fixture
def test_config():
    """Create a test configuration with temporary directories"""
    with tempfile.TemporaryDirectory() as temp_dir:
        config = Config()
        config.CHROMA_PATH = os.path.join(temp_dir, "test_chroma_db")
        config.ANTHROPIC_API_KEY = "test-key"
        config.ANTHROPIC_MODEL = "claude-sonnet-4-20250514"
        config.EMBEDDING_MODEL = "all-MiniLM-L6-v2"
        config.CHUNK_SIZE = 200  # Smaller for tests
        config.CHUNK_OVERLAP = 50
        config.MAX_RESULTS = 3
        config.MAX_HISTORY = 2
        yield config


@pytest.fixture
def sample_course_content():
    """Sample course content for testing"""
    return """Course Title: Introduction to Python Programming
Course Instructor: Test Instructor

Lesson 1: Python Basics
Python is a high-level programming language that is easy to learn and use.
Variables in Python are created by assigning values to them.

Lesson 2: Data Types  
Python has several built-in data types including integers, floats, strings, and lists.
Lists are ordered collections of items that can be modified after creation."""


@pytest.fixture
def sample_course_file(sample_course_content):
    """Create a temporary course file for testing"""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
        f.write(sample_course_content)
        temp_path = f.name
    
    yield temp_path
    
    # Cleanup
    if os.path.exists(temp_path):
        os.unlink(temp_path)




@pytest.fixture
def rag_system(test_config):
    """Create a RAG system instance for testing"""
    with patch('ai_generator.anthropic.Anthropic') as mock_anthropic:
        # Mock the Anthropic client
        mock_client = Mock()
        mock_anthropic.return_value = mock_client
        
        # Create RAG system
        system = RAGSystem(test_config)
        system.mock_client = mock_client  # Store reference for test access
        
        yield system