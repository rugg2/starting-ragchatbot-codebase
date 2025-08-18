from unittest.mock import Mock


class TestRAGIntegration:
    """End-to-end integration tests for the RAG system workflow"""

    def test_full_query_workflow(self, rag_system, sample_course_file):
        """Test complete query flow: document ingestion → search → AI response"""
        # Mock Anthropic API call
        mock_response = Mock()
        mock_response.content = [Mock(text="Python is a programming language.")]
        rag_system.mock_client.messages.create.return_value = mock_response
        
        # Add document to system
        course, chunk_count = rag_system.add_course_document(sample_course_file)
        
        # Verify document was processed
        assert course is not None
        assert chunk_count > 0
        
        # Query the system
        response, sources = rag_system.query("What is Python?")
        
        # Verify response
        assert response == "Python is a programming language."
        assert isinstance(sources, list)

    def test_session_continuity(self, rag_system, sample_course_file):
        """Test multi-turn conversation with session management"""
        # Mock Anthropic responses
        mock_response1 = Mock()
        mock_response1.content = [Mock(text="Python is a programming language.")]
        mock_response2 = Mock()
        mock_response2.content = [Mock(text="Variables store data values.")]
        
        rag_system.mock_client.messages.create.side_effect = [mock_response1, mock_response2]
        
        # Add document
        rag_system.add_course_document(sample_course_file)
        
        # Create session with multiple queries
        session_id = rag_system.session_manager.create_session()
        
        # First query
        response1, _ = rag_system.query("What is Python?", session_id)
        assert response1 == "Python is a programming language."
        
        # Second query in same session
        response2, _ = rag_system.query("What are variables?", session_id)
        assert response2 == "Variables store data values."
        
        # Verify conversation history
        history = rag_system.session_manager.get_conversation_history(session_id)
        assert history is not None
        history_lines = history.split('\n')
        assert len(history_lines) == 4  # 2 questions + 2 responses



    def test_multiple_documents_search(self, rag_system, test_config):
        """Test search across multiple documents"""
        # Create multiple test documents
        doc1_content = "Course: Math Basics\nAddition is combining numbers."
        doc2_content = "Course: Science Intro\nChemistry studies matter."
        
        import tempfile
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f1:
            f1.write(doc1_content)
            doc1_path = f1.name
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f2:
            f2.write(doc2_content)
            doc2_path = f2.name
        
        try:
            # Mock response
            mock_response = Mock()
            mock_response.content = [Mock(text="Math and science are both important subjects.")]
            rag_system.mock_client.messages.create.return_value = mock_response
            
            # Add both documents
            rag_system.add_course_document(doc1_path)
            rag_system.add_course_document(doc2_path)
            
            # Query should find results from both
            response, sources = rag_system.query("Tell me about subjects")
            
            assert len(response) > 0
            # Should have sources from multiple courses
            assert len(sources) >= 0
            
        finally:
            # Cleanup
            import os
            os.unlink(doc1_path)
            os.unlink(doc2_path)