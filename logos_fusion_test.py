"""
================================================================================
LOGOS FUSION v1.0 - COMPREHENSIVE TEST SUITE
================================================================================

Tests cover:
- Basic functionality
- Edge cases
- S-gap handling
- Performance benchmarks
- Comparison with simple baselines

================================================================================
"""

import numpy as np
import time
from logos_fusion import logos_origin_compressor, LogosResolution

def test_basic_linear():
    """Test 1: Perfect linear data"""
    print("\n" + "="*80)
    print("TEST 1: Perfect Linear Data")
    print("="*80)
    
    x = np.linspace(0, 10, 20)
    y = 2 * x + 5
    
    compressed = logos_origin_compressor(x, y, epsilon=0.01)
    resolver = LogosResolution(compressed)
    
    # Should compress to 2 entries (1 segment + endpoint)
    assert len(compressed) == 2, f"Expected 2 entries, got {len(compressed)}"
    
    # Test queries
    test_points = [0, 2.5, 5.0, 7.5, 10.0]
    for xq in test_points:
        predicted = resolver.query(xq)
        expected = 2 * xq + 5
        assert predicted is not None, f"Query {xq} returned None"
        assert abs(predicted - expected) < 0.01, f"Error at X={xq}: {abs(predicted - expected)}"
    
    # Test extrapolation rejection
    assert resolver.query(-1) is None, "Should reject extrapolation (left)"
    assert resolver.query(11) is None, "Should reject extrapolation (right)"
    
    print(f"  ✅ Compressed {len(x)} → {len(compressed)} entries")
    print(f"  ✅ All queries within epsilon")
    print(f"  ✅ Extrapolation correctly rejected")


def test_quadratic():
    """Test 2: Quadratic data Y = 0.05X²"""
    print("\n" + "="*80)
    print("TEST 2: Quadratic Data (Y = 0.05X²)")
    print("="*80)
    
    x = np.linspace(0, 10, 50)
    y = 0.05 * x**2
    
    compressed = logos_origin_compressor(x, y, epsilon=0.5)
    resolver = LogosResolution(compressed)
    
    # Verify honesty (all points within epsilon)
    max_error = 0
    for i in range(len(x)):
        predicted = resolver.query(x[i])
        if predicted is not None:
            error = abs(predicted - y[i])
            max_error = max(max_error, error)
    
    assert max_error <= 0.5, f"Max error {max_error} exceeds epsilon 0.5"
    
    print(f"  ✅ Compressed {len(x)} → {len(compressed)} entries")
    print(f"  ✅ Max error: {max_error:.4f} ≤ epsilon")
    print(f"  ✅ Compression ratio: {100*(1-len(compressed)/len(x)):.1f}%")


def test_s_gaps():
    """Test 3: S-gap detection"""
    print("\n" + "="*80)
    print("TEST 3: S-Gap Detection")
    print("="*80)
    
    # Two islands separated by gap
    x = np.array([0, 1, 2, 10, 11, 12])
    y = np.array([0, 10, 20, 100, 110, 120])
    
    compressed = logos_origin_compressor(x, y, epsilon=0.1, S=5)
    resolver = LogosResolution(compressed)
    
    # Queries in first island should work
    assert resolver.query(1.0) is not None, "Should interpolate in first island"
    assert resolver.query(2.0) is not None, "Should interpolate in first island"
    
    # Queries in gap should return None
    assert resolver.query(5.0) is None, "Should reject query in gap"
    assert resolver.query(7.0) is None, "Should reject query in gap"
    
    # Queries in second island should work
    assert resolver.query(11.0) is not None, "Should interpolate in second island"
    assert resolver.query(12.0) is not None, "Should interpolate in second island"
    
    print(f"  ✅ Islands detected correctly")
    print(f"  ✅ Gap queries rejected")
    print(f"  ✅ Island queries accepted")


def test_noisy_data():
    """Test 4: Noisy data handling"""
    print("\n" + "="*80)
    print("TEST 4: Noisy Data")
    print("="*80)
    
    np.random.seed(42)
    x = np.linspace(0, 10, 100)
    y = 2 * x + np.random.normal(0, 0.5, 100)
    
    compressed = logos_origin_compressor(x, y, epsilon=1.0)
    resolver = LogosResolution(compressed)
    
    # Verify all training points within epsilon
    errors = []
    for i in range(len(x)):
        predicted = resolver.query(x[i])
        if predicted is not None:
            errors.append(abs(predicted - y[i]))
    
    max_error = max(errors)
    assert max_error <= 1.0, f"Max error {max_error} exceeds epsilon"
    
    print(f"  ✅ Compressed {len(x)} → {len(compressed)} entries")
    print(f"  ✅ Max error: {max_error:.4f} ≤ epsilon")
    print(f"  ✅ Mean error: {np.mean(errors):.4f}")


def test_edge_cases():
    """Test 5: Edge cases"""
    print("\n" + "="*80)
    print("TEST 5: Edge Cases")
    print("="*80)
    
    # Single segment
    x1 = np.array([0, 1])
    y1 = np.array([0, 10])
    c1 = logos_origin_compressor(x1, y1, epsilon=0.1)
    assert len(c1) == 2, "Two-point dataset should produce 2 entries"
    
    # All same Y (horizontal line)
    x2 = np.array([0, 1, 2, 3, 4])
    y2 = np.array([5, 5, 5, 5, 5])
    c2 = logos_origin_compressor(x2, y2, epsilon=0.01)
    assert len(c2) == 2, "Horizontal line should compress to 2 entries"
    
    # Zigzag pattern
    x3 = np.array([0, 1, 2, 3, 4, 5])
    y3 = np.array([0, 5, 1, 6, 2, 7])
    c3 = logos_origin_compressor(x3, y3, epsilon=0.5)
    # Should create multiple segments
    assert len(c3) > 2, "Zigzag should create multiple segments"
    
    print(f"  ✅ Two-point dataset: {len(c1)} entries")
    print(f"  ✅ Horizontal line: {len(c2)} entries")
    print(f"  ✅ Zigzag pattern: {len(c3)} entries")


def test_performance():
    """Test 6: Performance benchmark"""
    print("\n" + "="*80)
    print("TEST 6: Performance Benchmark")
    print("="*80)
    
    sizes = [100, 500, 1000, 5000]
    
    for n in sizes:
        # Generate smooth data
        x = np.linspace(0, 100, n)
        y = np.sin(x / 10) + 0.5 * np.sin(x / 3)
        
        # Compression
        start = time.time()
        compressed = logos_origin_compressor(x, y, epsilon=0.1)
        comp_time = time.time() - start
        
        # Query benchmark
        resolver = LogosResolution(compressed)
        queries = np.random.uniform(0, 100, 1000)
        
        start = time.time()
        for q in queries:
            resolver.query(q)
        query_time = time.time() - start
        
        compression_ratio = 100 * (1 - len(compressed) / n)
        
        print(f"  N={n:5d}: Compress={comp_time*1000:6.2f}ms, "
              f"Query={query_time*1000:6.2f}ms (1000 queries), "
              f"Ratio={compression_ratio:5.1f}%")


def test_comparison_with_baseline():
    """Test 7: Comparison with simple linear interpolation"""
    print("\n" + "="*80)
    print("TEST 7: Comparison with Linear Interpolation Baseline")
    print("="*80)
    
    # Generate test data
    x = np.linspace(0, 10, 50)
    y = 0.1 * x**2 + np.random.normal(0, 0.1, 50)
    
    # Logos Fusion
    compressed = logos_origin_compressor(x, y, epsilon=0.5)
    resolver = LogosResolution(compressed)
    
    # Simple baseline: store all points
    def baseline_interp(xq):
        if xq < x[0] or xq > x[-1]:
            return None
        idx = np.searchsorted(x, xq)
        if idx == 0:
            return y[0]
        if idx == len(x):
            return y[-1]
        # Linear interpolation between adjacent points
        x0, x1 = x[idx-1], x[idx]
        y0, y1 = y[idx-1], y[idx]
        return y0 + (y1 - y0) * (xq - x0) / (x1 - x0)
    
    # Compare on test points
    test_x = np.linspace(0, 10, 100)
    logos_errors = []
    baseline_errors = []
    
    for xq in test_x:
        # Find true value (using finer interpolation)
        true_y = 0.1 * xq**2
        
        logos_pred = resolver.query(xq)
        if logos_pred is not None:
            logos_errors.append(abs(logos_pred - true_y))
        
        baseline_pred = baseline_interp(xq)
        if baseline_pred is not None:
            baseline_errors.append(abs(baseline_pred - true_y))
    
    print(f"  Storage:")
    print(f"    Logos Fusion: {len(compressed)} entries")
    print(f"    Baseline: {len(x)} entries")
    print(f"    Reduction: {100*(1-len(compressed)/len(x)):.1f}%")
    print(f"  Mean Absolute Error:")
    print(f"    Logos Fusion: {np.mean(logos_errors):.4f}")
    print(f"    Baseline: {np.mean(baseline_errors):.4f}")


def run_all_tests():
    """Run complete test suite"""
    print("="*80)
    print("LOGOS FUSION v1.0 - COMPREHENSIVE TEST SUITE")
    print("="*80)
    
    tests = [
        test_basic_linear,
        test_quadratic,
        test_s_gaps,
        test_noisy_data,
        test_edge_cases,
        test_performance,
        test_comparison_with_baseline
    ]
    
    passed = 0
    failed = 0
    
    for test in tests:
        try:
            test()
            passed += 1
        except AssertionError as e:
            print(f"\n  ❌ FAILED: {e}")
            failed += 1
        except Exception as e:
            print(f"\n  ❌ ERROR: {e}")
            failed += 1
    
    print("\n" + "="*80)
    print("TEST SUMMARY")
    print("="*80)
    print(f"  Passed: {passed}/{len(tests)}")
    print(f"  Failed: {failed}/{len(tests)}")
    
    if failed == 0:
        print("\n  ✅ ALL TESTS PASSED")
    else:
        print(f"\n  ❌ {failed} TEST(S) FAILED")
    
    print("="*80)


if __name__ == "__main__":
    run_all_tests()
 
