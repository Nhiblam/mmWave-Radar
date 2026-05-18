# Stress Test Results

## Test Configuration

- System under test: distributed mmWave radar ingestion and fusion pipeline
- Data source: three radar-node feeds or replayed JSONL logs
- Target frame rate: 5-10 Hz end-to-end visualization
- Local persistence target: SQLite WAL mode for concurrent writes
- Runtime target: sustained multi-hour operation

## Results

| Metric | Value |
| --- | --- |
| Sustained database throughput | 800 writes/second |
| Long-run database reliability | 0 dropped writes during 6-hour stress test |
| Parallel sensor feeds | 3 |
| Visualization/replay frame rate | approximately 9-10 Hz |
| Radar-node baseline frame rate | 10 Hz |
| Radar-node frame delivery | 99.97% over sustained 5-minute runs |
| Radar-node jitter | about 5.9 ms standard deviation |
| Serial stream sync loss | under 0.03%, with automatic re-sync |

## Observations

- SQLite WAL mode was sufficient for the three-feed prototype and allowed concurrent writes during sensor ingestion.
- The most important reliability issue on the hardware side was stream robustness, not the fusion math itself. UART stream misalignment was handled with automatic re-sync and health monitoring.
- The PyQt desktop display should be considered a visualization client. The core data path can continue operating independently from the viewer.
- The main bottlenecks to revisit before larger deployments are Python process scheduling jitter on small Linux edge nodes, serial parsing throughput, and the cost of clustering/fusion as point density increases.

## Next Optimizations

- Keep the radar parser and MQTT uploader non-blocking so visualization cannot back up ingestion.
- Add longer replay benchmarks using recorded multi-node sessions.
- Profile DBSCAN and feature-matching cost as point count increases.
- Add a hardware-in-the-loop smoke test for UART stream re-sync when physical radar nodes are available.
