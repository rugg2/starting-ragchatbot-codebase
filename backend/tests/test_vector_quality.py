import numpy as np
from sentence_transformers import SentenceTransformer


class TestVectorQuality:
    """Tests for vector similarity and search quality"""

    def test_embedding_similarity_quality(self, rag_system, sample_course_file):
        """Test that similar queries return semantically related results"""
        # Add document to system
        rag_system.add_course_document(sample_course_file)
        
        # Test semantic similarity between related queries
        query1 = "What is Python programming?"
        query2 = "Tell me about Python language"
        query3 = "What are data structures?"  # Unrelated
        
        # Get embeddings for comparison
        embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
        emb1 = embedding_model.encode([query1])
        emb2 = embedding_model.encode([query2])
        emb3 = embedding_model.encode([query3])
        
        # Calculate cosine similarity
        def cosine_similarity(a, b):
            return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
        
        sim_1_2 = cosine_similarity(emb1[0], emb2[0])
        sim_1_3 = cosine_similarity(emb1[0], emb3[0])
        
        # Related queries should be more similar than unrelated ones
        assert sim_1_2 > sim_1_3
        assert sim_1_2 > 0.7  # High similarity threshold for related queries

    def test_search_result_relevance(self, rag_system, sample_course_file):
        """Test that search results are actually relevant to the query"""
        # Add document with known content
        rag_system.add_course_document(sample_course_file)
        
        # Search for specific content we know exists
        search_results = rag_system.vector_store.search("Python programming language")
        
        # Verify we got results
        assert not search_results.is_empty()
        assert len(search_results.documents) > 0
        
        # Check that results contain relevant keywords
        combined_text = " ".join(search_results.documents).lower()
        assert "python" in combined_text
        
        # Check distances are reasonable (lower is better)
        assert all(distance < 1.0 for distance in search_results.distances)


    def test_search_ranking_quality(self, rag_system):
        """Test that search results are ranked by relevance"""
        # Create content with clear relevance ranking
        highly_relevant = "Python is the best programming language for data science and machine learning."
        somewhat_relevant = "Programming languages like Java and Python are popular choices."
        less_relevant = "The snake called python is found in tropical regions."
        
        from models import CourseChunk
        chunks = [
            CourseChunk(
                course_title="Test Course",
                lesson_number=1,
                chunk_index=0,
                content=highly_relevant
            ),
            CourseChunk(
                course_title="Test Course", 
                lesson_number=1,
                chunk_index=1,
                content=somewhat_relevant
            ),
            CourseChunk(
                course_title="Test Course",
                lesson_number=1, 
                chunk_index=2,
                content=less_relevant
            )
        ]
        
        # Add chunks to vector store
        rag_system.vector_store.add_course_content(chunks)
        
        # Search for programming-related query
        results = rag_system.vector_store.search("Python programming language")
        
        # Should get results
        assert not results.is_empty()
        
        # Most relevant should have smallest distance (best match)
        if len(results.distances) > 1:
            # First result should be most relevant (smallest distance)
            assert results.distances[0] <= results.distances[1]
            
            # Highly relevant content should appear in top results
            top_content = results.documents[0].lower()
            assert "programming language" in top_content or "data science" in top_content