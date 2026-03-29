"""Parallel Benchmark Runner - Run all benchmarks simultaneously"""

import subprocess
import time
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
import queue

# Benchmark scripts to run
BENCHMARKS = [
    "bench_mf.py",
    "bench_lightgcn.py", 
    "bench_ncf.py",
    "bench_two_tower.py",
    "bench_deepfm.py",
    "bench_cmf.py",
    "bench_bi_tgcf.py",
    "bench_deepapf.py",
]

SCRIPTS_DIR = Path(__file__).parent
RESULTS_DIR = SCRIPTS_DIR.parent.parent / "artifacts" / "results"

def run_benchmark(script_name):
    """Run a single benchmark script and capture output."""
    start_time = time.time()
    
    try:
        # Run the benchmark script
        result = subprocess.run(
            ["python3", script_name],
            cwd=SCRIPTS_DIR,
            capture_output=True,
            text=True,
            timeout=1800  # 30 minutes timeout
        )
        
        end_time = time.time()
        duration = end_time - start_time
        
        # Parse results from JSON file if it exists
        results = {}
        result_file = RESULTS_DIR / f"{script_name.replace('bench_', '').replace('.py', '')}.json"
        
        if result_file.exists():
            try:
                with open(result_file, 'r') as f:
                    results = json.load(f)
            except Exception as e:
                print(f"Error parsing results for {script_name}: {e}")
        
        return {
            "script": script_name,
            "success": result.returncode == 0,
            "duration": duration,
            "stdout": result.stdout,
            "stderr": result.stderr,
            "results": results
        }
        
    except subprocess.TimeoutExpired:
        return {
            "script": script_name,
            "success": False,
            "duration": 1800,
            "stdout": "",
            "stderr": "Benchmark timed out after 30 minutes",
            "results": {}
        }
    except Exception as e:
        return {
            "script": script_name,
            "success": False,
            "duration": 0,
            "stdout": "",
            "stderr": str(e),
            "results": {}
        }

def print_status(status_queue):
    """Print real-time status updates."""
    while True:
        try:
            msg = status_queue.get(timeout=0.1)
            if msg == "DONE":
                break
            print(msg)
        except queue.Empty:
            continue

def main():
    print("🚀 Starting Parallel Benchmark Runner")
    print("=" * 60)
    
    # Check if scripts directory exists
    if not SCRIPTS_DIR.exists():
        print(f"❌ Scripts directory not found: {SCRIPTS_DIR}")
        return
    
    # Ensure results directory exists
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    
    # Status queue for real-time updates
    status_queue = queue.Queue()
    
    # Start status printer thread
    status_thread = threading.Thread(target=print_status, args=(status_queue,))
    status_thread.daemon = True
    status_thread.start()
    
    print(f"📊 Running {len(BENCHMARKS)} benchmarks in parallel...")
    print(f"📁 Scripts directory: {SCRIPTS_DIR}")
    print(f"📁 Results directory: {RESULTS_DIR}")
    print()
    
    # Run benchmarks in parallel
    start_time = time.time()
    
    with ThreadPoolExecutor(max_workers=min(10, len(BENCHMARKS))) as executor:
        # Submit all benchmarks
        future_to_script = {
            executor.submit(run_benchmark, script): script 
            for script in BENCHMARKS
        }
        
        # Track completed benchmarks
        completed = []
        failed = []
        
        # Process results as they complete
        for future in as_completed(future_to_script):
            script = future_to_script[future]
            status_queue.put(f"🔄 Processing {script}...")
            
            try:
                result = future.result()
                
                if result["success"]:
                    completed.append(result)
                    ndcg = result["results"].get("ndcg@10", "N/A")
                    status_queue.put(f"✅ {script} - NDCG@10: {ndcg} - Time: {result['duration']:.1f}s")
                else:
                    failed.append(result)
                    status_queue.put(f"❌ {script} - Failed: {result['stderr'][:100]}...")
                    
            except Exception as e:
                status_queue.put(f"💥 {script} - Exception: {str(e)}")
                failed.append({"script": script, "error": str(e)})
    
    total_time = time.time() - start_time
    
    # Signal status printer to stop
    status_queue.put("DONE")
    status_thread.join()
    
    # Print final summary
    print("\n" + "=" * 60)
    print("📊 PARALLEL BENCHMARK RESULTS")
    print("=" * 60)
    
    print(f"\n⏱️  Total Time: {total_time:.1f}s")
    print(f"✅ Completed: {len(completed)}/{len(BENCHMARKS)}")
    print(f"❌ Failed: {len(failed)}/{len(BENCHMARKS)}")
    
    if completed:
        print("\n✅ Successfully Completed:")
        print("┌─────────────────────┬──────────────┬──────────────┬──────────────┐")
        print("│ Algorithm          │ NDCG@10      │ Recall@10    │ Train Time   │")
        print("├─────────────────────┼──────────────┼──────────────┼──────────────┤")
        
        # Sort by NDCG@10
        completed.sort(key=lambda x: x["results"].get("ndcg@10", 0), reverse=True)
        
        for result in completed:
            algo = result["script"].replace("bench_", "").replace(".py", "")
            ndcg = result["results"].get("ndcg@10", 0)
            recall = result["results"].get("recall@10", 0)
            train_time = result["results"].get("train_time_s", 0)
            print(f"│ {algo:<19} │ {ndcg:>12.4f} │ {recall:>12.4f} │ {train_time:>11.2f}s │")
        
        print("└─────────────────────┴──────────────┴──────────────┴──────────────┘")
    
    if failed:
        print("\n❌ Failed Benchmarks:")
        for result in failed:
            script = result["script"]
            error = result.get("stderr", result.get("error", "Unknown error"))
            print(f"  • {script}: {error[:100]}...")
    
    # Performance analysis
    if completed:
        print("\n🎯 Performance Analysis:")
        
        # Best performing
        best = max(completed, key=lambda x: x["results"].get("ndcg@10", 0))
        best_algo = best["script"].replace("bench_", "").replace(".py", "")
        best_ndcg = best["results"].get("ndcg@10", 0)
        print(f"  🏆 Best: {best_algo} (NDCG@10={best_ndcg:.4f})")
        
        # Fastest
        fastest = min(completed, key=lambda x: x["results"].get("train_time_s", float('inf')))
        fastest_algo = fastest["script"].replace("bench_", "").replace(".py", "")
        fastest_time = fastest["results"].get("train_time_s", 0)
        print(f"  ⚡ Fastest: {fastest_algo} ({fastest_time:.1f}s)")
        
        # Speed comparison
        sequential_time = sum(r["results"].get("train_time_s", 0) for r in completed)
        parallel_time = max(r["results"].get("train_time_s", 0) for r in completed)
        speedup = sequential_time / parallel_time if parallel_time > 0 else 0
        
        print(f"  📈 Speedup: {speedup:.1f}x (parallel vs sequential)")
    
    print(f"\n🎉 Parallel benchmarking completed in {total_time:.1f}s!")
    print("💡 Next time: Use this script for much faster benchmarking!")

if __name__ == "__main__":
    main()
