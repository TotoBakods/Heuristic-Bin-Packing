
import time
import numpy as np
import random
from optimizer import repair_solution_compact, create_random_solution_array

def run_benchmark():
    print("Benchmarking Warehouse Optimizer Performance...")
    
    # Setup test case with 200 items (as per user complaint)
    num_items = 200
    warehouse_dims = (100.0, 100.0, 10.0) # Standard large warehouse
    
    # Create random item properties
    # items_props: (N, 8) cols: len, wid, hgt, can_rot, stackable, access_freq, weight, category_id
    items_props = np.zeros((num_items, 9), dtype=np.float32)
    for i in range(num_items):
        l = random.uniform(0.5, 2.0)
        w = random.uniform(0.5, 2.0)
        h = random.uniform(0.5, 2.0)
        items_props[i] = [
            l, w, h,
            1.0, # can_rotate
            1.0, # stackable
            random.random(), # freq
            random.uniform(5.0, 50.0), # weight
            random.randint(0, 5), # category_hash
            0.0 # fragility
        ]
        
    allocation_zones = None # Standard full warehouse
    valid_z = [0.0]
    
    print(f"Generating random solution for {num_items} items...")
    start_gen = time.time()
    # Create initial random solution (without repair)
    solution = create_random_solution_array(num_items, warehouse_dims, items_props, allocation_zones)
    print(f"Generation took: {time.time() - start_gen:.4f}s")
    
    print(f"Running repair_solution_compact (Original)...")
    start_time = time.time()
    
    # Run repair 10 times to get average
    iterations = 5
    for i in range(iterations):
        iter_start = time.time()
        # We process a copy to ensure fair test each time
        test_sol = solution.copy()
        repaired = repair_solution_compact(test_sol, items_props, warehouse_dims, allocation_zones, valid_z)
        print(f"  Iter {i+1}: {time.time() - iter_start:.4f}s")
        
    avg_time = (time.time() - start_time) / iterations

    print(f"Average Repair Time: {avg_time:.4f}s per call")
    
    # --- NEW BENCHMARK ---
    from optimizer_fast import repair_solution_heightmap
    print(f"\nRunning repair_solution_heightmap (New Fast)...")
    start_time_fast = time.time()
    
    for i in range(iterations):
        iter_start = time.time()
        test_sol = solution.copy()
        repaired = repair_solution_heightmap(test_sol, items_props, warehouse_dims, allocation_zones, valid_z)
        print(f"  Iter {i+1}: {time.time() - iter_start:.4f}s")
        
    avg_time_fast = (time.time() - start_time_fast) / iterations
    print(f"Average Fast Repair Time: {avg_time_fast:.4f}s per call")
    
    speedup = avg_time / avg_time_fast if avg_time_fast > 0 else 0
    print(f"Speedup: {speedup:.2f}x")
    
    if avg_time_fast < 0.1:
        print("PERFORMANCE: EXCELLENT (< 0.1s)")
    else:
        print("PERFORMANCE: OK (Could be better)")

if __name__ == "__main__":
    run_benchmark()
