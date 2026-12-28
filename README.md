# gpu-throttle-monitor

NVIDIA GPU throttling monitor written in Rust, with a graphical interface (eframe + egui). The application collects data from `nvidia-smi`, detects throttling states (temperature, power, clocks, etc.) and displays the results in a real-time UI.

<img width="1457" height="1052" alt="image" src="https://github.com/user-attachments/assets/8c24a736-81b4-491d-8f75-ac7f59c07693" />


## Features

- **Native graphical interface** in Rust with `eframe`/`egui` (no external dependencies other than `eframe`).
- **Two data sources** via `nvidia-smi`:
  - `perf_collector`: performance collection (`nvidia-smi -q -d PERFORMANCE -l 2`), with telemetry parsing.
  - `query_collector`: complementary collection via `--query-gpu` (fields such as temperature, power, clocks, the state of each GPU), with support for field degradation.
- **Multiple GPUs** supported, with sorting and identification by canonical key.
- **Log panel** (`log_panel`), **banner** (`banner`), **GPU cards** (`gpu_card`), **telemetry column** (`telemetry_column`) and **reasons column** (`reasons_column`).
- **Redraw every 2 seconds** (via `request_repaint_after`), with no CPU busy-loop.
- **Late initialization handling** for `nvidia-smi`: the GUI opens even without data/without a GPU.

## Requirements

- Rust (stable toolchain, via `rustup`).
- `nvidia-smi` from NVIDIA (driver) — **optional** to run it; without a GPU the application opens without data.

## How to build

The project already includes a `Cargo.toml` (with `eframe = "0.38"`, compatible with the `eframe::App` trait, whose mandatory method is `ui`).

```bash
# clone
git clone github.com/mitvix/gpu-throttle-monitor/
cd gpu-throttle-monitor

# build (debug)
cargo build

# build (release)
cargo build --release

# run
cargo run

# Install it in the bin path (requires sudo rights)
sudo cp target/release/gpu-throttle-monitor /usr/local/bin/gpu-throttle-monitor
```

## License

This code is Free Software and is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Support and Warranty

None. If you find errors, better ways of doing things or bugs, feel free to fix them.
Synthetic code reviewed with Qwen4-35B-A3B-GGUF UD-1Q2_M.
