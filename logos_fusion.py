"""
================================================================================
LOGOS FUSION v1.0 - FINAL DESIGN (Optimized O(N))
================================================================================

SLRM Team: Alex · Gemini · ChatGPT · Claude · Grok · Meta AI
License: MIT
Version: v1.0 

================================================================================
KEY RULE OF ORIGIN:
Every time you close a segment, you save its end point as [X_end, Y_end, NaN]
BEFORE starting the next segment.

STRUCTURE:
- [X, W, B]     ← Segment (W≠NaN, B≠NaN)
- [X, Y, NaN]   ← Exact point (Y≠NaN, B=NaN)

COMPRESSION ALGORITHM:
- Dynamic slope window (O(N)) to guarantee honesty with epsilon.
================================================================================
"""

import numpy as np

def logos_origin_compressor(dataset_x, dataset_y, epsilon, S=0):
    """
    Honest 1D dataset compressor using Greedy Optimal Buffer algorithm.
    
    Compresses a dataset while guaranteeing maximum error ≤ epsilon.
    Uses dynamic slope windowing for O(n) complexity.
    
    Parameters:
        dataset_x: 1D array of X values (must be strictly increasing)
        dataset_y: 1D array of Y values (same length as dataset_x)
        epsilon: Maximum allowed error (≥ 0)
        S: Gap threshold (≥ 0). If gap between consecutive X > S, 
           treat as discontinuity. S=0 disables gap detection.
    
    Returns:
        NumPy array of shape (N, 3) where each row is:
        - [X, W, B]: Linear segment Y = W*X + B
        - [X, Y, NaN]: Exact point (island or endpoint)
    
    Algorithm:
        Uses a "Greedy Optimal Buffer" - a dynamic window [p_inf, p_sup]
        that tracks valid slopes. The window tightens as points are added,
        ensuring all intermediate points stay within ±epsilon.
    
    Complexity:
        O(n) time, O(n) space
    
    Example:
        >>> x = np.array([0, 1, 2, 3, 4, 5])
        >>> y = np.array([0, 10, 20, 30, 40, 50])
        >>> compressed = logos_origin_compressor(x, y, epsilon=0.1)
        >>> print(len(compressed))  # Typically 2 entries
        2
    """
    
    # Validation
    if len(dataset_x) != len(dataset_y):
        raise ValueError("dataset_x and dataset_y must have same length")
    
    n_points = len(dataset_x)
    if n_points < 2:
        return np.array([])
    
    if not np.all(np.diff(dataset_x) > 0):
        raise ValueError("dataset_x must be strictly increasing")
    
    if epsilon < 0:
        raise ValueError("epsilon must be non-negative")
    
    if S < 0:
        raise ValueError("S must be non-negative")
    
    optimized_data = []
    start_idx = 0
    i = 1
    
    # Slope window control
    p_sup = None
    p_inf = None
    
    while i < n_points:
        x0, y0 = dataset_x[start_idx], dataset_y[start_idx]
        xi, yi = dataset_x[i], dataset_y[i]
        dx = xi - x0
        
        # A. Check gap S
        if S > 0 and (dataset_x[i] - dataset_x[i-1] > S):
            if i - 1 > start_idx:
                dx_f = dataset_x[i-1] - x0
                slope = (dataset_y[i-1] - y0) / dx_f
                intercept = y0 - slope * x0
                optimized_data.append([x0, slope, intercept])
                optimized_data.append([dataset_x[i-1], dataset_y[i-1], np.nan])
            else:
                optimized_data.append([x0, y0, np.nan])
            
            start_idx = i
            p_sup, p_inf = None, None
            i += 1
            continue
        
        # B. Calculate current slope
        slope_i = (yi - y0) / dx if abs(dx) > 1e-12 else 0
        
        # C. Window Logic (Replaces O(n²) retrospective validation)
        
        # Initialize window at the first point after start_idx
        if p_sup is None:
            p_sup = (yi + epsilon - y0) / dx
            p_inf = (yi - epsilon - y0) / dx
            i += 1
            if i == n_points: # Dataset closing case
                optimized_data.append([x0, slope_i, y0 - slope_i * x0])
                optimized_data.append([dataset_x[-1], dataset_y[-1], np.nan])
            continue

        # Check if current slope breaks the window
        if slope_i > p_sup or slope_i < p_inf:
            # Epsilon violated - close at i-1
            final_idx = i - 1
            
            if final_idx == start_idx:
                optimized_data.append([x0, y0, np.nan])
                start_idx = i
            else:
                dx_f = dataset_x[final_idx] - x0
                slope_f = (dataset_y[final_idx] - y0) / dx_f
                intercept_f = y0 - slope_f * x0
                optimized_data.append([x0, slope_f, intercept_f])
                
                # ALEX'S RULE: Gap after final_idx?
                if i < n_points and S > 0 and (dataset_x[i] - dataset_x[final_idx] > S):
                    optimized_data.append([dataset_x[final_idx], dataset_y[final_idx], np.nan])
                
                start_idx = final_idx
            
            p_sup, p_inf = None, None # Reset window
            # i does not increase, re-evaluated in the new cycle
        else:
            # Point is valid: Tighten the window
            p_act_sup = (yi + epsilon - y0) / dx
            p_act_inf = (yi - epsilon - y0) / dx
            
            if p_act_sup < p_sup: p_sup = p_act_sup
            if p_act_inf > p_inf: p_inf = p_act_inf
            
            i += 1
            
            # Last segment of the dataset
            if i == n_points:
                optimized_data.append([x0, slope_i, y0 - slope_i * x0])
                optimized_data.append([dataset_x[-1], dataset_y[-1], np.nan])
    
    return np.array(optimized_data)

class LogosResolution:
    """
    Ultra-fast inference engine for compressed models.
    
    Query complexity: O(log n) via binary search
    """
    def __init__(self, optimized_array):
        if len(optimized_array) == 0:
            raise ValueError("optimized_array cannot be empty")
        self.data = optimized_array
        self.x_supports = optimized_array[:, 0]
        self.weights = optimized_array[:, 1]
        self.biases = optimized_array[:, 2]
        self.x_min = self.x_supports[0]
        self.x_max = self.x_supports[-1]
    
    def query(self, x_q):
        """
        Perform inference at query point x_q.
        
        Returns:
            float: Predicted Y value
            None: If extrapolation or gap (S-discontinuity)
        """
        if x_q < self.x_min or x_q > self.x_max: return None
        idx = np.searchsorted(self.x_supports, x_q, side='right') - 1
        X, W, B = self.x_supports[idx], self.weights[idx], self.biases[idx]
        if np.isnan(B):
            return W if abs(x_q - X) < 1e-12 else None
        return W * x_q + B


# ==========================================
# HELPER FUNCTIONS (Optional)
# ==========================================
def save_compressed_model(compressed_array, filepath, format='npy'):
    """
    Save compressed model to disk.
    
    Parameters:
        compressed_array: Output from logos_origin_compressor
        filepath: Path to save file
        format: 'npy' (binary, fast) or 'csv' (text, human-readable)
    
    Example:
        compressed = logos_origin_compressor(x, y, epsilon=0.1)
        save_compressed_model(compressed, 'model.npy')
    """
    if format == 'npy':
        np.save(filepath, compressed_array)
    elif format == 'csv':
        np.savetxt(filepath, compressed_array, 
                   delimiter=',',
                   header='X_support,Weight_or_Y,Bias_or_NaN',
                   comments='# Logos Fusion v1.0 compressed model\n# ')
    else:
        raise ValueError(f"Format '{format}' not supported. Use 'npy' or 'csv'")


def load_compressed_model(filepath, format='npy'):
    """
    Load compressed model from disk.
    
    Parameters:
        filepath: Path to model file
        format: 'npy' (binary) or 'csv' (text)
    
    Returns:
        NumPy array ready for LogosResolution
    
    Example:
        compressed = load_compressed_model('model.npy')
        resolver = LogosResolution(compressed)
    """
    if format == 'npy':
        return np.load(filepath)
    elif format == 'csv':
        return np.loadtxt(filepath, delimiter=',', skiprows=2)
    else:
        raise ValueError(f"Format '{format}' not supported. Use 'npy' or 'csv'")

# ==========================================
# COMPREHENSIVE TESTS
# ==========================================
if __name__ == "__main__":
    print("="*80)
    print("LOGOS FUSION v1.0")
    print("="*80)
    print("\nRULE: Every closed segment saves its end point")
    print("="*80)
    
    # Test 1: Simple dataset without gaps
    print("\n--- TEST 1: Simple Linear (no gaps S) ---")
    x1 = np.array([0, 1, 2, 3, 4, 5])
    y1 = np.array([0, 10, 20, 30, 40, 50])
    
    c1 = logos_origin_compressor(x1, y1, epsilon=0.01, S=0)
    print(f"Dataset: {len(x1)} points → Compressed: {len(c1)} entries")
    print("\nOptimized array:")
    for i, row in enumerate(c1):
        X, W, B = row
        if np.isnan(B):
            print(f"  [{i}] X={X:.1f}, Y={W:.1f}, NaN  ← Exact point")
        else:
            print(f"  [{i}] X={X:.1f}, W={W:.2f}, B={B:.2f}  ← Segment")
    
    r1 = LogosResolution(c1)
    print("\nQueries:")
    for q in [0.0, 2.5, 5.0, 6.0]:
        res = r1.query(q)
        print(f"  X={q:.1f}: {f'Y={res:.2f}' if res is not None else 'None (extrapolation)'}")
    
    # Test 2: Dataset with gap S (Alex's case)
    print("\n--- TEST 2: With gap S (S=4) ---")
    x2 = np.array([0, 1, 2, 7, 8])
    y2 = np.array([0, 10, 20, 70, 80])
    
    c2 = logos_origin_compressor(x2, y2, epsilon=0.1, S=4)
    print(f"Dataset: {len(x2)} points → Compressed: {len(c2)} entries")
    print(f"Gap S between X=2 and X=7: {7-2} > S={4}")
    print("\nOptimized array:")
    for i, row in enumerate(c2):
        X, W, B = row
        if np.isnan(B):
            print(f"  [{i}] X={X:.1f}, Y={W:.1f}, NaN  ← Exact point")
        else:
            print(f"  [{i}] X={X:.1f}, W={W:.2f}, B={B:.2f}  ← Segment")
    
    r2 = LogosResolution(c2)
    print("\nQueries (critical cases):")
    test_cases = [
        (1.5, "Inside the first segment"),
        (2.0, "End point of the first segment"),
        (3.5, "INSIDE GAP S (must give NaN)"),
        (7.0, "Start of the second segment"),
        (7.5, "Inside the second segment"),
        (8.0, "Last point of the dataset"),
        (9.0, "Extrapolation")
    ]
    
    for q, desc in test_cases:
        res = r2.query(q)
        status = f'Y={res:.2f}' if res is not None else 'NaN'
        print(f"  X={q:.1f}: {status:<10} ← {desc}")
    
    # Test 3: Dataset with multiple segments and gaps
    print("\n--- TEST 3: Multiple segments ---")
    x3 = np.array([0, 1, 2, 3, 10, 11, 12, 20, 21])
    y3 = np.array([0, 10, 20, 30, 100, 110, 120, 200, 210])
    
    c3 = logos_origin_compressor(x3, y3, epsilon=0.1, S=5)
    print(f"Dataset: {len(x3)} points → Compressed: {len(c3)} entries")
    print("\nOptimized array:")
    for i, row in enumerate(c3):
        X, W, B = row
        if np.isnan(B):
            print(f"  [{i}] X={X:.1f}, Y={W:.1f}, NaN")
        else:
            print(f"  [{i}] X={X:.1f}, W={W:.2f}, B={B:.2f}")
    
    r3 = LogosResolution(c3)
    print("\nQueries:")
    for q in [1.5, 3.0, 5.0, 11.0, 15.0, 20.5]:
        res = r3.query(q)
        print(f"  X={q:.1f}: {f'Y={res:.2f}' if res is not None else 'NaN (gap)'}")
    
    print("\n" + "="*80)
    print("✅ Complete tests")
    print("="*80)
 
