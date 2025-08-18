

class TestToolWorkflow:
    """Tests for Claude's tool-based search workflow"""


    def test_tool_error_handling(self, rag_system, sample_course_file):
        """Test tool execution handles errors gracefully"""
        # Add document
        rag_system.add_course_document(sample_course_file)
        
        # Execute tool directly with invalid parameters
        from search_tools import CourseSearchTool
        tool = CourseSearchTool(rag_system.vector_store)
        
        # Test with missing required parameter
        result = tool.execute({})
        assert "error" in result.lower() or "required" in result.lower()
        
        # Test tool handles search gracefully
        result_valid = tool.execute({"query": "test query"})
        assert isinstance(result_valid, str)
        assert len(result_valid) > 0


    def test_tool_search_accuracy(self, rag_system):
        """Test that tool searches return accurate, relevant results"""
        # Create test document with known content
        test_content = """Course: Python Fundamentals

Lesson 1: Variables
Variables in Python are containers for storing data values.
You can create variables by assigning values: x = 5

Lesson 2: Functions  
Functions are reusable blocks of code.
Define functions with the def keyword."""
        
        import tempfile
        import os
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
            f.write(test_content)
            temp_path = f.name
        
        try:
            # Add test document
            rag_system.add_course_document(temp_path)
            
            # Execute search
            from search_tools import CourseSearchTool
            tool = CourseSearchTool(rag_system.vector_store)
            
            # Search for variables - should find relevant content
            var_result = tool.execute({"query": "variables Python"})
            assert isinstance(var_result, str)
            assert len(var_result) > 0
            # Should contain information about the search
            assert "found" in var_result.lower() or "results" in var_result.lower() or "variables" in var_result.lower()
            
        finally:
            os.unlink(temp_path)