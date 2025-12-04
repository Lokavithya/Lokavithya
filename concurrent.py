import threading
import time
import random
import sys
from typing import Any, Optional, Dict

# Set a high recursion limit for deep linked list operations, though standard list usage is fine.
# Setting it high is good practice for complex recursive structures, though not strictly needed here.
# sys.setrecursionlimit(2000)

class Node:
    """Represents a node in the Doubly Linked List."""
    def __init__(self, key: Any, value: Any):
        self.key = key
        self.value = value
        self.prev: Optional[Node] = None
        self.next: Optional[Node] = None

class SimulatedStorageLayer:
    """
    Mocks a synchronized, persistent storage layer (e.g., a database).
    Implements a Write-Through policy target.
    """
    def __init__(self):
        # The internal storage (mocked persistence)
        self._store: Dict[Any, Any] = {}
        # Lock to ensure atomic read/write operations on the simulated storage
        self._lock = threading.Lock()
        self.write_count = 0

    def write(self, key: Any, value: Any) -> None:
        """Synchronized write operation to persistence."""
        with self._lock:
            # Simulate I/O latency
            time.sleep(0.0001) 
            self._store[key] = value
            self.write_count += 1
            # print(f"  [Storage] Wrote {key}") # Uncomment for debugging

    def read(self, key: Any) -> Optional[Any]:
        """Synchronized read operation from persistence."""
        with self._lock:
            return self._store.get(key)
    
    def get_size(self) -> int:
        """Returns the current size of the persistent store."""
        with self._lock:
            return len(self._store)

class ConcurrentLRUCache:
    """
    Thread-safe Least Recently Used (LRU) Cache implementation with O(1) complexity.
    It implements a Write-Through policy via the associated StorageLayer.
    """
    def __init__(self, capacity: int, storage: SimulatedStorageLayer):
        if capacity <= 0:
            raise ValueError("Capacity must be positive.")
        self.capacity = capacity
        self.storage = storage
        
        # Dictionary for O(1) lookups: key -> Node
        self._map: Dict[Any, Node] = {} 
        
        # Dummy head and tail nodes for the doubly linked list (DLL)
        self.head: Node = Node(None, None) 
        self.tail: Node = Node(None, None)
        self.head.next = self.tail
        self.tail.prev = self.head
        
        # RLock for robust synchronization: protects _map and DLL structure
        self._lock = threading.RLock()

    # --- Private DLL Helpers (Assume lock is held by caller) ---

    def _remove_node(self, node: Node):
        """Removes a node from the DLL."""
        node.prev.next = node.next
        node.next.prev = node.prev
        node.prev = None
        node.next = None

    def _add_to_front(self, node: Node):
        """Adds a node right after the dummy head."""
        node.next = self.head.next
        node.prev = self.head
        self.head.next.prev = node
        self.head.next = node

    def _move_to_front(self, node: Node):
        """Moves an existing node to the front (most recently used)."""
        self._remove_node(node)
        self._add_to_front(node)

    # --- Public API ---
    
    def get(self, key: Any) -> Optional[Any]:
        """
        Retrieves a value from the cache. Updates recency if found. O(1).
        """
        with self._lock:
            node = self._map.get(key)
            if node:
                # Cache hit: update recency
                self._move_to_front(node)
                return node.value
            else:
                # Cache miss: could read from storage if desired, but we'll 
                # keep this implementation simple and rely on 'put' to populate.
                return None

    def put(self, key: Any, value: Any) -> None:
        """
        Inserts or updates a value. O(1).
        Implements the Write-Through policy.
        """
        # 1. Synchronized Write-Through to Storage (occurs before cache update)
        # Note: In a real distributed system, you might lock the cache, 
        # then write to storage, then update the cache. However, to show 
        # Write-Through *after* the operation, we can do it here, or after 
        # the lock is released. For maximal cache concurrency, we release the cache lock first.
        
        # Perform cache update logic first.
        with self._lock:
            node = self._map.get(key)
            
            if node:
                # Existing key: update value and move to front
                node.value = value
                self._move_to_front(node)
            else:
                # New key: create node, add to map and front
                new_node = Node(key, value)
                self._map[key] = new_node
                self._add_to_front(new_node)
                
                # Check capacity and evict LRU if needed
                if len(self._map) > self.capacity:
                    lru_node = self.tail.prev # Least recently used node
                    self._remove_node(lru_node)
                    del self._map[lru_node.key]

        # 2. Write-Through (happens immediately after successful cache operation)
        # This call is outside the cache's RLock, allowing other threads to access 
        # the cache while the I/O-simulated storage write is happening.
        self.storage.write(key, value)


# --- Benchmarking Harness ---

def worker_task(cache: ConcurrentLRUCache, num_operations: int, thread_id: int, write_ratio: float, key_range: int):
    """Worker function for stress testing."""
    for _ in range(num_operations):
        key = random.randint(1, key_range)
        
        if random.random() < write_ratio:
            # Write operation (put)
            value = f"v-{key}-{thread_id}-{random.random()}"
            cache.put(key, value)
        else:
            # Read operation (get)
            cache.get(key)

def run_benchmark(
    cache_capacity: int, 
    key_range: int, 
    num_threads: int, 
    ops_per_thread: int, 
    write_ratio: float
):
    """Runs the multi-threaded stress test."""
    
    # Initialize cache and storage
    storage = SimulatedStorageLayer()
    cache = ConcurrentLRUCache(cache_capacity, storage)
    
    total_operations = num_threads * ops_per_thread
    
    print(f"\n--- Starting Benchmark ---")
    print(f"Capacity: {cache_capacity}, Key Range: 1-{key_range}, Threads: {num_threads}, Total Ops: {total_operations}, Write Ratio: {write_ratio*100:.0f}%")
    
    threads = []
    start_time = time.perf_counter()
    
    # Create and start threads
    for i in range(num_threads):
        thread = threading.Thread(
            target=worker_task, 
            args=(cache, ops_per_thread, i, write_ratio, key_range),
            name=f"Worker-{i}"
        )
        threads.append(thread)
        thread.start()

    # Wait for all threads to complete
    for thread in threads:
        thread.join()

    end_time = time.perf_counter()
    duration = end_time - start_time
    
    # Calculate metrics
    ops_per_second = total_operations / duration
    storage_writes = storage.write_count

    print(f"\n--- Results ---")
    print(f"Duration: {duration:.4f} seconds")
    print(f"Total Operations: {total_operations}")
    print(f"Cache Throughput (Ops/sec): {ops_per_second:.2f}")
    print(f"Storage Writes (Total): {storage_writes}")
    print(f"Cache Final Size: {len(cache._map)}")
    print(f"Storage Final Size: {storage.get_size()}")
    
    return ops_per_second

# --- Execution ---

if __name__ == '__main__':
    
    # Baseline: Single-threaded (for comparison)
    baseline_ops = run_benchmark(
        cache_capacity=100, 
        key_range=500, 
        num_threads=1, 
        ops_per_thread=2000, 
        write_ratio=0.5
    )

    # Test Case 1: High Contention (High Read/Write, Moderate Threads)
    test1_ops = run_benchmark(
        cache_capacity=100, 
        key_range=500, 
        num_threads=4, 
        ops_per_thread=2000, 
        write_ratio=0.5
    )

    # Test Case 2: High Concurrency, Read-Heavy
    test2_ops = run_benchmark(
        cache_capacity=100, 
        key_range=500, 
        num_threads=8, 
        ops_per_thread=5000, 
        write_ratio=0.2
    )

    print("\n\n--- Comparison Summary ---")
    print(f"Single-Threaded Baseline (50% Write): {baseline_ops:.2f} Ops/sec")
    print(f"Test 1 (4 Threads, 50% Write): {test1_ops:.2f} Ops/sec")
    print(f"Test 2 (8 Threads, 20% Write): {test2_ops:.2f} Ops/sec")
