"""
Custom Priority Queues for SSSP Algorithms
Designed to work natively with NetworkX node identifiers.
"""

import math
from collections import deque
from typing import Dict, List, Tuple, Optional, Any

# =============================================================================
# 1. D-ary Heap (DaryHeap)
# =============================================================================
class DaryHeap:
    """
    A true D-ary heap implementation with decrease-key support.
    Uses a position map (pos) to track elements for O(1) lookup during decrease_key.
    Time Complexity: O(log_d V) push, pop, and decrease_key.
    """
    def __init__(self, d: int = 4):
        self.d = d
        self.heap: List[List[Any]] = []  # List of [key, value]
        self.pos: Dict[Any, int] = {}    # Map value -> index in heap
        
    def _parent(self, i: int) -> int:
        return (i - 1) // self.d
        
    def _child(self, i: int, j: int) -> int:
        return self.d * i + j
        
    def _swap(self, i: int, j: int) -> None:
        self.heap[i], self.heap[j] = self.heap[j], self.heap[i]
        self.pos[self.heap[i][1]] = i
        self.pos[self.heap[j][1]] = j
        
    def push(self, key: float, value: Any) -> None:
        if value in self.pos:
            self.decrease_key(value, key)
            return
        idx = len(self.heap)
        self.heap.append([key, value])
        self.pos[value] = idx
        self._sift_up(idx)
        
    def _sift_up(self, i: int) -> None:
        while i > 0:
            p = self._parent(i)
            if self.heap[i][0] < self.heap[p][0]:
                self._swap(i, p)
                i = p
            else:
                break
                
    def _sift_down(self, i: int) -> None:
        n = len(self.heap)
        while True:
            min_idx = i
            min_key = self.heap[i][0]
            for j in range(1, self.d + 1):
                child_idx = self._child(i, j)
                if child_idx < n:
                    if self.heap[child_idx][0] < min_key:
                        min_key = self.heap[child_idx][0]
                        min_idx = child_idx
                else:
                    break
            if min_idx != i:
                self._swap(i, min_idx)
                i = min_idx
            else:
                break
                
    def pop(self) -> Optional[Tuple[float, Any]]:
        if not self.heap:
            return None
        min_item = self.heap[0]
        del self.pos[min_item[1]]
        if len(self.heap) > 1:
            last_item = self.heap.pop()
            self.heap[0] = last_item
            self.pos[last_item[1]] = 0
            self._sift_down(0)
        else:
            self.heap.pop()
        return min_item[0], min_item[1]
        
    def decrease_key(self, value: Any, new_key: float) -> None:
        if value not in self.pos:
            self.push(new_key, value)
            return
        idx = self.pos[value]
        if new_key < self.heap[idx][0]:
            self.heap[idx][0] = new_key
            self._sift_up(idx)
            
    def __bool__(self) -> bool:
        return len(self.heap) > 0

    def __len__(self) -> int:
        return len(self.heap)


# =============================================================================
# 2. Circular Bucket Queue (CircularQueue - Dial's Queue)
# =============================================================================
class CircularQueue:
    """
    Circular bucket array queue for Dial's algorithm.
    Indices map to buckets by (dist % size).
    Time Complexity: O(1) amortized per operation when max edge weight C is small.
    """
    def __init__(self, size: int) -> None:
        self._size: int = max(size, 1)
        self._buckets: List[deque] = [deque() for _ in range(self._size)]
        self._pointer: int = 0
        self._count: int = 0

    def store(self, node_id: Any, dist: float) -> None:
        if dist == math.inf:
            return
        idx = int(dist) % self._size
        self._buckets[idx].append(node_id)
        self._count += 1

    def next(self) -> Optional[Any]:
        if self._count == 0:
            return None
        for _ in range(self._size):
            b = self._buckets[self._pointer]
            if b:
                self._count -= 1
                return b.popleft()
            self._pointer = (self._pointer + 1) % self._size
        return None

    def __bool__(self) -> bool:
        return self._count > 0

    def __len__(self) -> int:
        return self._count


# =============================================================================
# 3. Monotone Radix Heap (RadixHeap)
# =============================================================================
class RadixHeap:
    """
    Monotone Radix Heap for integer SSSP.
    Designed to work with lazy deletion.
    Time Complexity: O(log C) amortized per operation.
    """
    def __init__(self, max_key: int) -> None:
        max_key = max(int(max_key), 1)
        self._bits: int = max_key.bit_length() + 1
        self._buckets: List[List[Tuple[int, Any]]] = [[] for _ in range(self._bits + 1)]
        self._last: int = 0
        self._count: int = 0

    def _bucket_for(self, key: int) -> int:
        if key == self._last:
            return 0
        return (int(key) ^ self._last).bit_length()

    def store(self, node_id: Any, dist: int) -> None:
        if dist == math.inf:
            return
        b = self._bucket_for(int(dist))
        self._buckets[b].append((int(dist), node_id))
        self._count += 1

    def next(self) -> Optional[Tuple[int, Any]]:
        if self._count == 0:
            return None
        for b, bucket in enumerate(self._buckets):
            if not bucket:
                continue
            if b == 0:
                self._count -= 1
                return bucket.pop()
            
            # Redistribution
            self._last = min(item[0] for item in bucket)
            items = bucket[:]
            bucket.clear()
            for dist, n_id in items:
                nb = self._bucket_for(dist)
                self._buckets[nb].append((dist, n_id))
            
            self._count -= 1
            return self._buckets[0].pop()
        return None

    def __bool__(self) -> bool:
        return self._count > 0

    def __len__(self) -> int:
        return self._count
