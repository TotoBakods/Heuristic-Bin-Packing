
import numpy as np
import math
import random


class HeightMap:
    def __init__(self, length, width, resolution=0.05):
        # Optimization: Use coarser resolution for speed (5cm is usually enough for warehouse scale)
        # If warehouse is very large (e.g. > 100m), we might want even coarser.
        
        # Limit grid size to max 2000x2000 to prevent memory issues (16MB)
        # If length/res > 2000, increase res.
        est_len = length / resolution
        est_wid = width / resolution
        if est_len > 2000 or est_wid > 2000:
            scale_factor = max(est_len / 2000, est_wid / 2000)
            resolution *= scale_factor
            
        self.resolution = resolution
        self.scale = 1.0 / resolution
        self.grid_len = int(math.ceil(length * self.scale))
        self.grid_wid = int(math.ceil(width * self.scale))
        
        # Initialize grid with 0.0 height
        # Using float32 for heights
        self.grid = np.zeros((self.grid_len + 1, self.grid_wid + 1), dtype=np.float32)
        
    def get_max_height(self, x, y, dx, dy):
        # Convert continuous coordinates to grid indices
        ix1 = int(x * self.scale)
        iy1 = int(y * self.scale)
        ix2 = int((x + dx) * self.scale)
        iy2 = int((y + dy) * self.scale)
        
        # Clamp to bounds
        ix1 = max(0, ix1)
        iy1 = max(0, iy1)
        ix2 = min(self.grid_len, ix2)
        iy2 = min(self.grid_wid, iy2)
        
        if ix2 <= ix1 or iy2 <= iy1:
            return 0.0
            
        # Get max value in the region efficiently using numpy slicing
        region = self.grid[ix1:ix2, iy1:iy2]
        if region.size == 0:
            return 0.0
        return np.max(region)
        
    def update_height(self, x, y, dx, dy, z_base, height):
        ix1 = int(x * self.scale)
        iy1 = int(y * self.scale)
        ix2 = int((x + dx) * self.scale)
        iy2 = int((y + dy) * self.scale)
        
        ix1 = max(0, ix1)
        iy1 = max(0, iy1)
        ix2 = min(self.grid_len, ix2)
        iy2 = min(self.grid_wid, iy2)
        
        if ix2 <= ix1 or iy2 <= iy1:
            return
            
        # Update region with new max height
        new_height = z_base + height
        self.grid[ix1:ix2, iy1:iy2] = np.maximum(self.grid[ix1:ix2, iy1:iy2], new_height)

def get_rotated_dims(l, w, h, rotation_code):
    """Returns (dx, dy, dz) based on rotation code 0-5."""
    code = int(rotation_code) % 6
    if code == 0: return l, w, h
    if code == 1: return w, l, h
    if code == 2: return l, h, w
    if code == 3: return h, l, w
    if code == 4: return w, h, l
    if code == 5: return h, w, l
    return l, w, h

def repair_solution_heightmap(solution, items_props, warehouse_dims, allocation_zones=None, valid_z=None):
    """
    Optimized repair function using 2D HeightMap.
    Complexity: O(N) roughly (grid updates are constant time relative to N, dependent on item size/resolution).
    Original was O(N^3) due to extensive collision checks.
    """
    wh_len = warehouse_dims[0]
    wh_wid = warehouse_dims[1]
    wh_hgt = warehouse_dims[2]
    
    num_items = len(solution)
    if num_items == 0: return solution
    

    # Initialize HeightMap
    # Resolution 5cm is good balance for speed/accuracy
    # Dynamic resolution based on item size could be even better, but 0.05 is safe for items > 0.2m
    resolution = 0.05
    hm = HeightMap(wh_len, wh_wid, resolution)
    
    # Sort indices (Same logic as original for consistency)
    # Priority 1: Fragility (Ascending) - 0 (Robust) first, 1 (Fragile) last
    # Priority 2: Weight (Descending) - Heavy items first
    # Priority 3: Volume (Descending) - Large items first
    fragility = items_props[:, 8]
    weights = items_props[:, 6]
    volumes = items_props[:, 0] * items_props[:, 1] * items_props[:, 2]
    
    indices = np.arange(num_items)
    sorted_indices = sorted(indices, key=lambda i: (fragility[i], -weights[i], -volumes[i], i))
    
    # Use provided zones or default to full warehouse
    use_zones = allocation_zones if allocation_zones else [{'x1':0, 'y1':0, 'x2':wh_len, 'y2':wh_wid, 'z1':0, 'z2':wh_hgt}]
    
    for idx in sorted_indices:
        l, w, h = items_props[idx, 0:3]
        can_rotate = int(items_props[idx, 3])
        
        # Try flat rotations for stability
        rots = [0, 1] if can_rotate else [int(solution[idx, 3])]
        
        target_x = solution[idx, 0]
        target_y = solution[idx, 1]
        
        best_pos = None # (x, y, z, rot, score)
        
        # Candidate Generation Strategy
        # To match original heuristic but faster, we generate a few candidate points
        # 1. Current target position
        # 2. Zone corners (randomized/jittered to avoid stacking in one column)
        # 3. "Gravity slide" (not easily doable without checking neighbors, so we stick to simple heuristics)
        
        candidates = []
        
        # Add target position (adjusted for center reference)
        # Note: solution x,y are CENTERS. HeightMap uses CORNERS.
        
        # Candidate 1: The optimizer's requested position
        candidates.append((target_x, target_y))
        
        # Candidate 2: A random position in a valid zone (Exploration)
        # Limit exploration to keep it fast
        for zne in use_zones:
             # Try 2 random spots per zone
             for _ in range(2):
                 rx = random.uniform(zne['x1'], zne['x2'])
                 ry = random.uniform(zne['y1'], zne['y2'])
                 candidates.append((rx, ry))

        # Evaluate Candidates
        # Valid candidates check
        
        for rot in rots:
            dim_x, dim_y, dim_z = get_rotated_dims(l, w, h, rot)
            
            for (cx, cy) in candidates:
                # Convert center to corner for map check
                min_x = cx - dim_x / 2
                min_y = cy - dim_y / 2
                max_x = cx + dim_x / 2
                max_y = cy + dim_y / 2
                
                # Check Bounds
                if min_x < 0 or min_y < 0 or max_x > wh_len or max_y > wh_wid:
                    # Clamp or skip? Let's Clamp to keep items inside
                    if min_x < 0: 
                        min_x = 0
                        max_x = dim_x
                    if min_y < 0: 
                        min_y = 0
                        max_y = dim_y
                    if max_x > wh_len:
                        max_x = wh_len
                        min_x = wh_len - dim_x
                    if max_y > wh_wid:
                        max_y = wh_wid
                        min_y = wh_wid - dim_y
                
                # Double check if item fits at all
                if min_x < 0 or min_y < 0: continue
                
                # Get Z from HeightMap
                z_floor = hm.get_max_height(min_x, min_y, dim_x, dim_y)
                
                # Check Zones Z limits
                valid_z_spot = False
                final_z = float('inf')
                
                # Find valid zone for this footprint and height
                for zne in use_zones:
                    # XY Overlap check
                    if (min_x >= zne['x1'] - 0.01 and max_x <= zne['x2'] + 0.01 and 
                        min_y >= zne['y1'] - 0.01 and max_y <= zne['y2'] + 0.01):
                        
                        zone_base = zne.get('z1', 0)
                        zone_ceil = zne.get('z2', wh_hgt)
                        
                        placement_z = max(z_floor, zone_base)
                        
                        # Apply discrete layers if strictly required (valid_z)
                        if valid_z and len(valid_z) > 1:
                             # Snap to nearest valid layer above placement_z
                             for vz in valid_z:
                                 if vz >= placement_z - 0.001:
                                     placement_z = vz
                                     break
                        
                        placement_top = placement_z + dim_z
                        
                        if placement_top <= zone_ceil + 0.001:
                            if placement_z < final_z:
                                final_z = placement_z
                                valid_z_spot = True
                
                if valid_z_spot:
                    # Score: Minimize Z, then dist to target
                    dist = (cx - target_x)**2 + (cy - target_y)**2
                    score = (final_z, dist)
                    
                    if best_pos is None or score < best_pos[4]:
                        # Store as center coordinates
                        center_x = min_x + dim_x/2
                        center_y = min_y + dim_y/2
                        best_pos = (center_x, center_y, final_z, rot, score, dim_x, dim_y, dim_z)

        # Place the item
        if best_pos:
            b_x, b_y, b_z, b_rot, _, b_dx, b_dy, b_dz = best_pos
        else:
            # Fallback (Should be rare if zones are valid): Stack on top of highest point in center
            # Or just at 0,0 top
            b_rot = rots[0]
            b_dx, b_dy, b_dz = get_rotated_dims(l, w, h, b_rot)
            b_x = wh_len / 2
            b_y = wh_wid / 2
            min_x = b_x - b_dx/2
            min_y = b_y - b_dy/2
            b_z = hm.get_max_height(min_x, min_y, b_dx, b_dy)
            
        # Update Solution Array
        solution[idx, 0] = b_x
        solution[idx, 1] = b_y
        solution[idx, 2] = b_z
        solution[idx, 3] = b_rot
        
        # Update Height Map
        hm.update_height(b_x - b_dx/2, b_y - b_dy/2, b_dx, b_dy, b_z, b_dz)
        
    return solution
