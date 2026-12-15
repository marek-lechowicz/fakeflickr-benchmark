"""Unit tests for batch_context function from main.py"""

import src.generators as generators
from src.generators import GeneratorContext
from src.main import batch_context

class MockGeneratorContext(GeneratorContext):
    """Mock GeneratorContext for testing"""
    def __init__(self, filename: str, width: int, height: int, seed: int = 0):
        super().__init__(
            prompt=f"Test prompt for {filename}",
            guidance_scale=7.5,
            height=height,
            width=width,
            num_inference_steps=20,
            output_path="/tmp/test",
            filename=filename,
            input_image_path=f"/tmp/test/{filename}",
            seed=seed,
            original_width=width,
            original_height=height,
            denoising_split=0.8
        )


class TestBatchContextBatchingDisabled:
    """Tests for batch_context when batching is disabled"""
    
    def setup_method(self):
        """Reset batching state before each test"""
        generators.GENERATION_BATCHING_ENABLED = False
        generators.GENERATION_BATCH_SIZE = 0
    
    def test_empty_list(self):
        """Test with empty context list"""
        result = batch_context([])
        assert result == []
    
    def test_single_context(self):
        """Test with single context"""
        ctx = MockGeneratorContext("img1.png", 512, 512)
        result = batch_context([ctx])
        assert len(result) == 1
        assert len(result[0]) == 1
        assert result[0][0] == ctx
    
    def test_multiple_contexts_same_dimensions(self):
        """Test with multiple contexts of same dimensions - should still create separate batches"""
        contexts = [
            MockGeneratorContext(f"img{i}.png", 512, 512, seed=i)
            for i in range(3)
        ]
        result = batch_context(contexts)
        
        # Each context should be in its own batch when batching is disabled
        assert len(result) == 3
        for i, batch in enumerate(result):
            assert len(batch) == 1
            assert batch[0] == contexts[i]
    
    def test_multiple_contexts_different_dimensions(self):
        """Test with multiple contexts of different dimensions"""
        contexts = [
            MockGeneratorContext("img1.png", 512, 512),
            MockGeneratorContext("img2.png", 768, 512),
            MockGeneratorContext("img3.png", 512, 768),
        ]
        result = batch_context(contexts)
        
        assert len(result) == 3
        for i, batch in enumerate(result):
            assert len(batch) == 1
            assert batch[0] == contexts[i]


class TestBatchContextBatchingEnabled:
    """Tests for batch_context when batching is enabled"""
    
    def setup_method(self):
        """Setup batching state before each test"""
        generators.GENERATION_BATCHING_ENABLED = True
        generators.GENERATION_BATCH_SIZE = 3
    
    def test_single_context(self):
        """Test with single context when batching enabled"""
        ctx = MockGeneratorContext("img1.png", 512, 512)
        result = batch_context([ctx])
        assert len(result) == 1
        assert len(result[0]) == 1
        assert result[0][0] == ctx
    
    def test_contexts_same_dimensions_under_batch_size(self):
        """Test with contexts of same dimensions below batch size"""
        contexts = [
            MockGeneratorContext(f"img{i}.png", 512, 512, seed=i)
            for i in range(2)
        ]
        result = batch_context(contexts)
        
        # All should be in one batch since batch_size is 3
        assert len(result) == 1
        assert len(result[0]) == 2
        assert result[0] == contexts
    
    def test_contexts_same_dimensions_exact_batch_size(self):
        """Test with contexts matching exact batch size"""
        contexts = [
            MockGeneratorContext(f"img{i}.png", 512, 512, seed=i)
            for i in range(3)
        ]
        result = batch_context(contexts)
        
        assert len(result) == 1
        assert len(result[0]) == 3
        assert result[0] == contexts
    
    def test_contexts_same_dimensions_exceeds_batch_size(self):
        """Test with contexts exceeding batch size - should create new batch"""
        contexts = [
            MockGeneratorContext(f"img{i}.png", 512, 512, seed=i)
            for i in range(5)
        ]
        result = batch_context(contexts)
        
        assert len(result) == 2
        assert len(result[0]) == 3  # First batch is full
        assert len(result[1]) == 2  # Second batch has remainder
        assert result[0] == contexts[:3]
        assert result[1] == contexts[3:]
    
    def test_contexts_different_dimensions_creates_new_batch(self):
        """Test that different dimensions create new batch"""
        contexts = [
            MockGeneratorContext("img1.png", 512, 512, seed=0),
            MockGeneratorContext("img2.png", 512, 512, seed=1),
            MockGeneratorContext("img3.png", 768, 512, seed=2),  # Different width
            MockGeneratorContext("img4.png", 768, 512, seed=3),
        ]
        result = batch_context(contexts)
        
        # Should have 2 batches: first 2 with 512x512, then 2 with 768x512
        assert len(result) == 2
        assert len(result[0]) == 2
        assert len(result[1]) == 2
        
        # Check dimensions
        assert all(ctx.width == 512 and ctx.height == 512 for ctx in result[0])
        assert all(ctx.width == 768 and ctx.height == 512 for ctx in result[1])
    
    def test_mixed_dimensions_with_batch_overflow(self):
        """Test complex scenario with different dimensions and batch size overflow"""
        contexts = [
            MockGeneratorContext("img1.png", 512, 512, seed=0),
            MockGeneratorContext("img2.png", 512, 512, seed=1),
            MockGeneratorContext("img3.png", 512, 512, seed=2),
            MockGeneratorContext("img4.png", 512, 512, seed=3),  # This should start new batch
            MockGeneratorContext("img5.png", 768, 512, seed=4),  # Different dimensions
            MockGeneratorContext("img6.png", 768, 512, seed=5),
        ]
        result = batch_context(contexts)
        
        assert len(result) == 3
        assert len(result[0]) == 3  # 512x512 batch reaches max size
        assert len(result[1]) == 1  # 512x512 overflow
        assert len(result[2]) == 2  # 768x512 batch
    
    def test_contexts_different_heights(self):
        """Test that different heights also create new batch"""
        contexts = [
            MockGeneratorContext("img1.png", 512, 512, seed=0),
            MockGeneratorContext("img2.png", 512, 512, seed=1),
            MockGeneratorContext("img3.png", 512, 768, seed=2),  # Different height
        ]
        result = batch_context(contexts)
        
        assert len(result) == 2
        assert result[0] == contexts[:2]
        assert result[1] == contexts[2:]
    
    def test_alternating_dimensions(self):
        """Test with alternating dimensions"""
        contexts = [
            MockGeneratorContext("img1.png", 512, 512, seed=0),
            MockGeneratorContext("img2.png", 768, 512, seed=1),
            MockGeneratorContext("img3.png", 512, 512, seed=2),  # Back to 512x512
            MockGeneratorContext("img4.png", 768, 512, seed=3),  # Back to 768x512
        ]
        result = batch_context(contexts)
        
        # Each dimension change should create new batch
        assert len(result) == 4
        for batch in result:
            assert len(batch) == 1


class TestBatchContextBatchSizeVariations:
    """Tests with different batch size configurations"""
    
    def test_batch_size_1(self):
        """Test with batch size of 1 - essentially no batching"""
        generators.GENERATION_BATCHING_ENABLED = True
        generators.GENERATION_BATCH_SIZE = 1
        
        contexts = [
            MockGeneratorContext(f"img{i}.png", 512, 512, seed=i)
            for i in range(3)
        ]
        result = batch_context(contexts)
        
        assert len(result) == 3
        for batch in result:
            assert len(batch) == 1
    
    def test_batch_size_large(self):
        """Test with large batch size"""
        generators.GENERATION_BATCHING_ENABLED = True
        generators.GENERATION_BATCH_SIZE = 100
        
        contexts = [
            MockGeneratorContext(f"img{i}.png", 512, 512, seed=i)
            for i in range(10)
        ]
        result = batch_context(contexts)
        
        # All should fit in one batch
        assert len(result) == 1
        assert len(result[0]) == 10


class TestBatchContextPreservesOrder:
    """Tests to verify order preservation in batching"""
    
    def setup_method(self):
        generators.GENERATION_BATCHING_ENABLED = True
        generators.GENERATION_BATCH_SIZE = 2
    
    def test_order_preserved_same_dimensions(self):
        """Test that order is preserved when batching"""
        contexts = [
            MockGeneratorContext(f"img{i}.png", 512, 512, seed=i)
            for i in range(4)
        ]
        result = batch_context(contexts)
        
        # Flatten the batches
        flattened = [ctx for batch in result for ctx in batch]
        assert flattened == contexts
    
    def test_order_preserved_mixed_dimensions(self):
        """Test order preservation with mixed dimensions"""
        contexts = [
            MockGeneratorContext("img1.png", 512, 512, seed=0),
            MockGeneratorContext("img2.png", 512, 512, seed=1),
            MockGeneratorContext("img3.png", 768, 512, seed=2),
            MockGeneratorContext("img4.png", 768, 512, seed=3),
        ]
        result = batch_context(contexts)
        
        flattened = [ctx for batch in result for ctx in batch]
        assert flattened == contexts


class TestBatchContextEdgeCases:
    """Tests for edge cases and special conditions"""
    
    def test_batching_toggled_off_then_on(self):
        """Test switching batching state"""
        ctx1 = MockGeneratorContext("img1.png", 512, 512)
        ctx2 = MockGeneratorContext("img2.png", 512, 512)
        
        # With batching off
        generators.GENERATION_BATCHING_ENABLED = False
        result_off = batch_context([ctx1, ctx2])
        assert len(result_off) == 2
        
        # With batching on
        generators.GENERATION_BATCHING_ENABLED = True
        generators.GENERATION_BATCH_SIZE = 10
        result_on = batch_context([ctx1, ctx2])
        assert len(result_on) == 1
    
    def test_many_different_dimensions(self):
        """Test with many different dimension combinations"""
        generators.GENERATION_BATCHING_ENABLED = True
        generators.GENERATION_BATCH_SIZE = 2
        
        contexts = [
            MockGeneratorContext("img1.png", 512, 512, seed=0),
            MockGeneratorContext("img2.png", 512, 512, seed=1),
            MockGeneratorContext("img3.png", 512, 512, seed=2),  # Exceeds batch size
            MockGeneratorContext("img4.png", 768, 512, seed=3),
            MockGeneratorContext("img5.png", 768, 512, seed=4),
            MockGeneratorContext("img6.png", 512, 768, seed=5),
        ]
        result = batch_context(contexts)
        
        # Verify structure
        assert sum(len(batch) for batch in result) == 6
        
        # Verify order preserved
        flattened = [ctx for batch in result for ctx in batch]
        assert flattened == contexts
    
    def test_preserves_context_properties(self):
        """Test that context properties are preserved through batching"""
        generators.GENERATION_BATCHING_ENABLED = True
        generators.GENERATION_BATCH_SIZE = 2
        
        ctx = MockGeneratorContext("test_image.png", 512, 512, seed=42)
        ctx.prompt = "Custom prompt"
        ctx.guidance_scale = 15.0
        
        result = batch_context([ctx])
        batched_ctx = result[0][0]
        
        assert batched_ctx.filename == "test_image.png"
        assert batched_ctx.width == 512
        assert batched_ctx.height == 512
        assert batched_ctx.seed == 42
        assert batched_ctx.prompt == "Custom prompt"
        assert batched_ctx.guidance_scale == 15.0


