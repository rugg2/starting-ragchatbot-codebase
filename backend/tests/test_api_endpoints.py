import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch


@pytest.fixture
def test_client():
    """Create a test client for the FastAPI app"""
    # Mock the RAG system to avoid real ChromaDB/Anthropic calls
    with patch('app.rag_system') as mock_rag:
        from app import app
        
        # Configure mock RAG system
        mock_rag.query.return_value = ("Test response", ["source1.txt", "source2.txt"])
        mock_rag.session_manager.create_session.return_value = "test-session-123"
        mock_rag.get_course_analytics.return_value = {
            "total_courses": 2,
            "course_titles": ["Course 1", "Course 2"]
        }
        
        client = TestClient(app)
        client.mock_rag = mock_rag  # Store reference for test access
        yield client


class TestAPIEndpoints:
    """Tests for FastAPI endpoints"""

    def test_query_endpoint_success(self, test_client):
        """Test successful query to /api/query endpoint"""
        query_data = {
            "query": "What is Python?",
            "session_id": "existing-session"
        }
        
        response = test_client.post("/api/query", json=query_data)
        
        # Verify response
        assert response.status_code == 200
        data = response.json()
        
        assert "answer" in data
        assert "sources" in data
        assert "session_id" in data
        assert data["answer"] == "Test response"
        assert data["sources"] == ["source1.txt", "source2.txt"]
        assert data["session_id"] == "existing-session"
        
        # Verify RAG system was called correctly
        test_client.mock_rag.query.assert_called_once_with("What is Python?", "existing-session")

    def test_query_endpoint_without_session(self, test_client):
        """Test query endpoint creates session when none provided"""
        query_data = {"query": "Tell me about variables"}
        
        response = test_client.post("/api/query", json=query_data)
        
        assert response.status_code == 200
        data = response.json()
        
        # Should create new session
        assert data["session_id"] == "test-session-123"
        test_client.mock_rag.session_manager.create_session.assert_called_once()

    def test_query_endpoint_validation(self, test_client):
        """Test query endpoint input validation"""
        # Test missing query
        response = test_client.post("/api/query", json={})
        assert response.status_code == 422  # Validation error
        
        # Test empty query
        response = test_client.post("/api/query", json={"query": ""})
        assert response.status_code == 200  # Should still work, handled by RAG system
        
        # Test invalid JSON
        response = test_client.post("/api/query", data="invalid json")
        assert response.status_code == 422

    def test_query_endpoint_error_handling(self, test_client):
        """Test query endpoint handles RAG system errors"""
        # Mock RAG system to raise exception
        test_client.mock_rag.query.side_effect = Exception("RAG system error")
        
        query_data = {"query": "What is Python?"}
        response = test_client.post("/api/query", json=query_data)
        
        assert response.status_code == 500
        data = response.json()
        assert "RAG system error" in data["detail"]

    def test_courses_endpoint_success(self, test_client):
        """Test successful request to /api/courses endpoint"""
        response = test_client.get("/api/courses")
        
        assert response.status_code == 200
        data = response.json()
        
        assert "total_courses" in data
        assert "course_titles" in data
        assert data["total_courses"] == 2
        assert data["course_titles"] == ["Course 1", "Course 2"]
        
        # Verify RAG system was called
        test_client.mock_rag.get_course_analytics.assert_called_once()

    def test_courses_endpoint_error_handling(self, test_client):
        """Test courses endpoint handles errors"""
        # Mock analytics to raise exception
        test_client.mock_rag.get_course_analytics.side_effect = Exception("Analytics error")
        
        response = test_client.get("/api/courses")
        
        assert response.status_code == 500
        data = response.json()
        assert "Analytics error" in data["detail"]

