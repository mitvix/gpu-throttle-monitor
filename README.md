# gpu-throttle-monitor

Monitor de throttling de GPUs NVIDIA em Rust, com interface gráfica (eframe + egui). A aplicação coleta dados de `nvidia-smi`, detecta estados de throttle (temperatura, energia, clocks, etc.) e exibe os resultados em uma UI em tempo real.

## Características

- **Interface gráfica nativa** em Rust com `eframe`/`egui` (sem dependências externas além do `eframe`).
- **Duas fontes de dados** via `nvidia-smi`:
  - `perf_collector`: coleta de performance (`nvidia-smi -q -d PERFORMANCE -l 2`), com parsing de telemetria.
  - `query_collector`: coleta complementar via `--query-gpu` (campos como temperatura, energia, clocks, estado de cada GPU), com suporte a degadação de campos.
- **Múltiplas GPUs** suportadas, com ordenação e identificação por chave canônica.
- **Painel de logs** (`log_panel`), **banner** (`banner`), **cartões de GPU** (`gpu_card`), **coluna de telemetria** (`telemetry_column`) e **coluna de motivos** (`reasons_column`).
- **Redesenha a cada 2 segundos** (via `request_repaint_after`), sem busy-loop de CPU.
- **Tratamento de inicialização tardia** do `nvidia-smi`: a GUI abre mesmo sem dados/sem GPU.

## Pré-requisitos

- Rust (toolchain estável, via `rustup`).
- `nvidia-smi` da NVIDIA (driver) — **opcional** para rodar; sem GPU a aplicação abre sem dados.

## Como compilar

O projeto já inclui um `Cargo.toml` (com `eframe = "0.38"`, compatível com o trait `eframe::App`, cujo método obrigatório é `ui`).

```bash
# clone
git clone github.com/mitvix/gpu-throttle-monitor/
cd gpu-throttle-monitor

# compilar (debug)
cargo build

# compilar (release)
cargo build --release

# executar
cargo run

# Colocar no path bin (Exige sudors)
sudo cp target/release/gpu-throttle-monitor /usr/local/bin/gpu-throttle-monitor
```

## Licença

Este código é Software Livre e está licenciado sob a Licença MIT - veja o arquivo [LICENSE](LICENSE) para detalhes.

## Suporte e Garantia

Nenhum, se encontrar erros, formas melhores de fazer ou bugs, fique a vontade para ajustar.
Código sintético revisado com Qwen4-35B-A3B-GGUF UD-1Q2_M.


