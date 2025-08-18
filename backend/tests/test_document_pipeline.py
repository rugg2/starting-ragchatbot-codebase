from models import Course, CourseChunk


class TestDocumentPipeline:
    """Tests for document processing and ChromaDB operations"""

    def test_document_to_course_conversion(self, sample_course_file):
        """Test document processing creates proper Course object"""
        from document_processor import DocumentProcessor
        
        processor = DocumentProcessor(chunk_size=200, chunk_overlap=50)
        course, chunks = processor.process_course_document(sample_course_file)
        
        # Verify Course object
        assert isinstance(course, Course)
        assert "Introduction to Python Programming" in course.title
        assert len(course.lessons) >= 1
        
        # Verify chunks
        assert len(chunks) > 0
        assert all(isinstance(chunk, CourseChunk) for chunk in chunks)
        assert all(chunk.course_title == course.title for chunk in chunks)

    def test_text_chunking_logic(self):
        """Test document chunking with different text sizes"""
        from document_processor import DocumentProcessor
        
        processor = DocumentProcessor(chunk_size=100, chunk_overlap=20)
        
        # Test basic chunking
        short_text = "This is a short text."
        chunks = processor.chunk_text(short_text)
        assert len(chunks) == 1
        
        # Test longer text
        long_text = "This is sentence one. " * 20  # Should create multiple chunks
        chunks = processor.chunk_text(long_text)
        assert len(chunks) > 1

    def test_basic_rag_system_integration(self, rag_system, sample_course_file):
        """Test basic RAG system functionality"""
        # Process document
        course, chunks = rag_system.add_course_document(sample_course_file)
        
        # Verify basic processing worked
        assert course is not None
        assert chunks > 0

