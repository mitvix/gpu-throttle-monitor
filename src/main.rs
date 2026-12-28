//! ============================================================================
//! gpu-throttle-monitor - Mostrador de Throttling de GPUs NVIDIA (Rust + eframe)
//! ============================================================================
//!
//! Fonte primaria de dados : `nvidia-smi -q -d PERFORMANCE -l 2` (modo loop de 2s),
//!                            consumida por STREAMING (um unico processo fica vivo;
//!                            nao ha relancamento de comando a cada ciclo, o que
//!                            mantém CPU e memoria minimos).
//! Fonte complementar      : `nvidia-smi --query-gpu=... --format=csv,noheader,nounits`
//!                            (temperatura, potencia, clocks e uso de forma leve,
//!                            com degradacao automatica de campos nao suportados).
//!
//! Foco do mostrador: SW Thermal Slowdown, SW Power Cap, HW Slowdown
//! (HW Thermal Slowdown e HW Power Brake Slowdown) de cada GPU instalada, com
//! identificacao visual imediata de THERMAL THROTTLING em condicoes extremas.
//!
//! Sem unsafe, sem dependencias alem de eframe.
//! Autor: Alex M.
//! Repositório: github.com/mitvix/gpu-throttle-monitor/
//! ============================================================================

#![deny(unsafe_code)]

use std::collections::{HashMap, VecDeque};
use std::io::{BufRead, BufReader};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use eframe::egui;

// ---------------------------------------------------------------------------
// Configuracao
// ---------------------------------------------------------------------------

/// Nome da aplicacao / titulo da janela.
const APP_NAME: &str = "GPU Throttle Monitor - nvidia-smi -q -d PERFORMANCE";

/// Intervalo de amostragem em ms (requisito: 2 segundos).
const SAMPLE_INTERVAL_MS: u64 = 2_000;

/// Intervalo de repaint da GUI (redesenha apenas quando ha dado novo).
const UI_REPAINT: Duration = Duration::from_millis(SAMPLE_INTERVAL_MS);

/// Backoff inicial/maximo ao reiniciar o coletor em modo loop.
const BACKOFF_MIN: Duration = Duration::from_secs(1);
const BACKOFF_MAX: Duration = Duration::from_secs(30);

/// Nº maximo de linhas mantidas no log interno (memoria limitada).
const LOG_MAX: usize = 200;

/// Nº maximo de amostras do historico (sparkline) por GPU.
const HISTORY_MAX: usize = 120;

/// Limite termico padrao para alertar antes do T.Limit de hardware.
const DEFAULT_TEMP_LIMIT: f32 = 83.0;

/// Altura do sparkline em pixels.
const SPARK_HEIGHT: f32 = 32.0;

/// Campos de telemetria buscados por --query-gpu (consultado a cada 2 s).
const QUERY_FIELDS_FULL: &str = concat!(
    "index,pci.bus_id,name,driver_version,pstate,temperature.gpu,",
    "utilization.gpu,utilization.memory,",
    "memory.used,memory.total,power.draw,power.limit,",
    "clocks.current.sm,clocks.max.sm,clocks.current.memory,fan.speed"
);

/// Subset sem clocks/fan (placas que nao expõem essas chaves).
const QUERY_FIELDS_SAFE: &str = concat!(
    "index,pci.bus_id,name,driver_version,pstate,temperature.gpu,",
    "utilization.gpu,utilization.memory,",
    "memory.used,memory.total,power.draw,power.limit"
);

/// Subset minimo (apenas o essencial para temperatura e estado).
const QUERY_FIELDS_MIN: &str = "index,pstate,temperature.gpu";

// ---------------------------------------------------------------------------
// Tipos de dominio
// ---------------------------------------------------------------------------

/// Estado de um motivo de throttling conforme reportado pelo NVML.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum ThrottleState {
    #[default]
    Unknown,
    NotActive,
    Active,
}

impl ThrottleState {
    pub fn label(self) -> &'static str {
        match self {
            ThrottleState::Active => "ATIVO",
            ThrottleState::NotActive => "Inativo",
            ThrottleState::Unknown => "N/D",
        }
    }
}

/// Categoria do motivo de throttling.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Category {
    /// Reducao de clock por temperatura (foco principal do mostrador).
    Thermal,
    /// Reducao por limite de energia / power brake.
    Power,
    /// Restricao de clock por politica/software.
    Clock,
    /// Estado ocioso (nao indica problema).
    Idle,
    Outro,
}

impl Category {
    pub fn label(self) -> &'static str {
        match self {
            Category::Thermal => "TERMICO",
            Category::Power => "ENERGIA",
            Category::Clock => "CLOCK",
            Category::Idle => "OCIOSO",
            Category::Outro => "OUTRO",
        }
    }
}

/// Severidade atribuida quando o motivo esta ativo.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum Severity {
    Info,
    Warning,
    Critical,
}

/// Situacao agregada de uma GPU.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum GpuStatus {
    Normal,
    Warning,
    Critical,
    SemDados,
}

impl GpuStatus {
    pub fn label(self) -> &'static str {
        match self {
            GpuStatus::Normal => "NORMAL",
            GpuStatus::Warning => "ATENCAO",
            GpuStatus::Critical => "THROTTLING CRITICO",
            GpuStatus::SemDados => "SEM DADOS",
        }
    }
}

/// Especificacao de um motivo de throttling conhecido.
#[derive(Clone, Copy)]
struct ReasonSpec {
    label: &'static str,
    category: Category,
    severity: Severity,
    rank: u8,
}

/// Motivos de `Clocks Throttle Reasons` / `Clocks Event Reasons` conhecidos.
static SPECS: [ReasonSpec; 15] = [
    ReasonSpec { label: "SW Thermal Slowdown", category: Category::Thermal, severity: Severity::Critical, rank: 0 },
    ReasonSpec { label: "HW Thermal Slowdown", category: Category::Thermal, severity: Severity::Critical, rank: 1 },
    ReasonSpec { label: "HW Power Brake Slowdown", category: Category::Power, severity: Severity::Critical, rank: 2 },
    ReasonSpec { label: "HW Slowdown", category: Category::Power, severity: Severity::Warning, rank: 3 },
    ReasonSpec { label: "SW Power Cap", category: Category::Power, severity: Severity::Warning, rank: 4 },
    ReasonSpec { label: "Thermal Cooling Action", category: Category::Thermal, severity: Severity::Warning, rank: 5 },
    ReasonSpec { label: "Applications Clocks Setting", category: Category::Clock, severity: Severity::Info, rank: 6 },
    ReasonSpec { label: "Display Clock Setting", category: Category::Clock, severity: Severity::Info, rank: 7 },
    ReasonSpec { label: "Sync Boost", category: Category::Clock, severity: Severity::Info, rank: 8 },
    ReasonSpec { label: "Clock Boost", category: Category::Clock, severity: Severity::Info, rank: 9 },
    ReasonSpec { label: "Low Utilization Clock Boost", category: Category::Clock, severity: Severity::Info, rank: 10 },
    ReasonSpec { label: "Thermal Design Current Limit", category: Category::Power, severity: Severity::Warning, rank: 11 },
    ReasonSpec { label: "Idle", category: Category::Idle, severity: Severity::Info, rank: 12 },
    ReasonSpec { label: "GPU Recovery", category: Category::Clock, severity: Severity::Critical, rank: 13 },
    ReasonSpec { label: "Software Power Capsule Limit", category: Category::Power, severity: Severity::Warning, rank: 14 },
];

/// Modelo de exibicao de um motivo (conhecido ou desconhecido).
#[derive(Clone)]
struct ReasonTemplate {
    label: String,
    category: Category,
    severity: Severity,
    rank: u8,
}

/// Cria o modelo de um motivo; desconhecidos caem em heuristica por nome
/// (compatibilidade com drivers que introduzam novos motivos).
fn reason_template(raw_label: &str) -> ReasonTemplate {
    if let Some(spec) = spec_of(raw_label) {
        return ReasonTemplate {
            label: spec.label.to_string(),
            category: spec.category,
            severity: spec.severity,
            rank: spec.rank,
        };
    }
    let key = canonical_key(raw_label);
    let (category, severity) = if key.contains("thermal") || key.contains("temp") {
        (Category::Thermal, Severity::Critical)
    } else if key.contains("power") || key.contains("brake") {
        (Category::Power, Severity::Critical)
    } else if key.contains("idle") {
        (Category::Idle, Severity::Info)
    } else {
        (Category::Outro, Severity::Warning)
    };
    ReasonTemplate {
        label: raw_label.trim().to_string(),
        category,
        severity,
        rank: 90,
    }
}

/// Um motivo de throttling observado na saida do nvidia-smi.
#[derive(Clone, Debug)]
pub struct Reason {
    pub label: String,
    pub category: Category,
    pub severity: Severity,
    pub rank: u8,
    pub value: String,
    pub state: ThrottleState,
    /// Indentacao na saida original (preserva a hierarquia HW -> sub-motivos).
    pub indent: usize,
    /// Ciclos consecutivos em que permaneceu ativo.
    pub active_streak: u32,
    /// Total de vezes observado como ativo.
    pub active_count: u64,
}

/// Telemetria da GPU (temperatura, energia, clocks, uso, memoria).
#[derive(Clone, Debug, Default)]
pub struct Telemetry {
    pub temp_c: Option<f32>,
    pub mem_temp_c: Option<f32>,
    pub temp_slowdown_c: Option<f32>,
    pub temp_shutdown_c: Option<f32>,
    pub power_w: Option<f32>,
    pub power_limit_w: Option<f32>,
    pub fan_pct: Option<f32>,
    pub util_gpu: Option<f32>,
    pub util_mem: Option<f32>,
    pub mem_used_mb: Option<f32>,
    pub mem_total_mb: Option<f32>,
    pub sm_clock_mhz: Option<f32>,
    pub sm_clock_max_mhz: Option<f32>,
    pub mem_clock_mhz: Option<f32>,
    pub pstate: Option<String>,
}

/// Estado consolidado de uma GPU.
#[derive(Clone, Debug, Default)]
pub struct GpuState {
    pub id: String,
    pub index: Option<u32>,
    pub bus_id: String,
    pub name: String,
    pub brand: String,
    pub serial: String,
    pub vbios: String,
    pub perf_state: String,
    pub reasons: Vec<Reason>,
    pub telemetry: Telemetry,
    pub temp_history: VecDeque<f32>,
    pub power_history: VecDeque<f32>,
    pub status_history: VecDeque<GpuStatus>,
    pub samples: u64,
    /// Verdadeiro quando a linha foi criada pelo coletor CSV e depois adotada
    /// pelo coletor de performance (evita duplicidade de GPUs na lista).
    pub adopted: bool,
}

impl GpuState {
    /// Atualiza contadores de atividade antes de limpar o ciclo.
    fn roll_cycle(&mut self) {
        for r in self.reasons.iter_mut() {
            if r.state == ThrottleState::Active {
                r.active_streak = r.active_streak.saturating_add(1);
                r.active_count = r.active_count.saturating_add(1);
            } else {
                r.active_streak = 0;
            }
        }
        self.reasons.clear();
        self.perf_state.clear();
        self.samples = self.samples.saturating_add(1);
    }

    /// Situacao agregada: throttling termico/power tem prioridade maxima.
    pub fn status(&self, temp_limit: f32) -> GpuStatus {
        let mut best = GpuStatus::Normal;
        for r in &self.reasons {
            if r.state == ThrottleState::Active {
                let mapped = match r.severity {
                    Severity::Critical => GpuStatus::Critical,
                    Severity::Warning => GpuStatus::Warning,
                    Severity::Info => GpuStatus::Normal,
                };
                if mapped > best {
                    best = mapped;
                }
            }
        }
        if let Some(t) = self.telemetry.temp_c {
            if let Some(slow) = self.telemetry.temp_slowdown_c {
                if t >= slow - 1.0 {
                    best = best.max(GpuStatus::Critical);
                }
            }
            if t >= temp_limit {
                best = best.max(GpuStatus::Warning);
            }
        }
        if best == GpuStatus::Normal && self.reasons.is_empty() && self.telemetry.temp_c.is_none() {
            return GpuStatus::SemDados;
        }
        best
    }

    pub fn thermal_active(&self) -> bool {
        self.reasons
            .iter()
            .any(|r| r.state == ThrottleState::Active && r.category == Category::Thermal)
    }

    pub fn power_active(&self) -> bool {
        self.reasons
            .iter()
            .any(|r| r.state == ThrottleState::Active && r.category == Category::Power)
    }

    pub fn active_reasons(&self) -> Vec<&Reason> {
        self.reasons
            .iter()
            .filter(|r| r.state == ThrottleState::Active)
            .collect()
    }

    /// Diagnostico em linguagem clara para os motivos ativos.
    pub fn diagnostics(&self) -> Vec<String> {
        let mut out = Vec::new();
        for r in self.active_reasons() {
            let text = match canonical_key(&r.label).as_str() {
                "hw_thermal_slowdown" => format!(
                    "{} ATIVO: o hardware esta reduzindo os clocks por temperatura \
                     (T.Limit de HW atingido). Reducao de clock e automatica.",
                    r.label
                ),
                "sw_thermal_slowdown" => format!(
                    "{} ATIVO: o driver esta reduzindo os clocks porque a temperatura \
                     excedeu o limite de operacao. Melhore o fluxo de ar/refrigeracao.",
                    r.label
                ),
                "hw_power_brake_slowdown" => format!(
                    "{} ATIVO: existe um sinal externo de POWER BRAKE (chassi/fonte) \
                     forçando a reducao de clock. Verifique PSU, cabos de power e \
                     slot/alimentação da placa.",
                    r.label
                ),
                "hw_slowdown" => format!(
                    "{} ATIVO: reducao de clocks por hardware (agregador dos motivos \
                     HW; veja os sub-motivos abaixo).",
                    r.label
                ),
                "sw_power_cap" => format!(
                    "{} ATIVO: a GPU esta limitada pelo limite de potencia configurado.",
                    r.label
                ),
                "thermal_cooling_action" => format!(
                    "{} ATIVO: acao de resfriamento termico em curso.",
                    r.label
                ),
                _ => format!("{} ATIVO ({}).", r.label, r.category.label()),
            };
            out.push(text);
        }
        out
    }
}

/// Estado global compartilhado entre a GUI e as threads coletoras.
pub struct Snapshot {
    pub gpus: Vec<GpuState>,
    pub driver_version: String,
    pub cuda_version: String,
    pub attached_gpus: Option<u32>,
    pub cycles: u64,
    pub started: Instant,
    pub last_perf_update: Option<Instant>,
    pub last_query_update: Option<Instant>,
    pub perf_alive: bool,
    pub query_alive: bool,
    pub fatal: Option<String>,
    pub log: VecDeque<String>,
}

impl Default for Snapshot {
    fn default() -> Self {
        Self {
            gpus: Vec::new(),
            driver_version: String::new(),
            cuda_version: String::new(),
            attached_gpus: None,
            cycles: 0,
            started: Instant::now(),
            last_perf_update: None,
            last_query_update: None,
            perf_alive: false,
            query_alive: false,
            fatal: None,
            log: VecDeque::new(),
        }
    }
}

/// Imagem imutavel do snapshot entregue a GUI (nao segura o lock durante o desenho).
#[derive(Clone, Default)]
pub struct FrameView {
    pub gpus: Vec<GpuState>,
    pub driver_version: String,
    pub cuda_version: String,
    pub attached_gpus: Option<u32>,
    pub cycles: u64,
    pub uptime: Duration,
    pub last_perf_update: Option<Instant>,
    pub last_query_update: Option<Instant>,
    pub perf_alive: bool,
    pub query_alive: bool,
    pub fatal: Option<String>,
    pub log: Vec<String>,
}

/// Estado do parser incremental de `nvidia-smi -q`.
pub struct PerfParser {
    current: Option<usize>,
    section: Option<(String, usize)>,
}

impl PerfParser {
    fn new() -> Self {
        Self {
            current: None,
            section: None,
        }
    }

    /// Processa uma linha da saida de `nvidia-smi -q -d PERFORMANCE`.
    pub fn apply_line(&mut self, raw: &str, snap: &mut Snapshot) {
        if raw.trim().is_empty() {
            return;
        }
        let indent = raw.len() - raw.trim_start_matches([' ', '\t']).len();
        let content = raw.trim();

        // 1) Cabecalho de GPU: "GPU 00000000:01:00.0" ou "GPU 0".
        if let Some(rest) = content.strip_prefix("GPU ") {
            let rest = rest.trim();
            let key = gpu_key(rest);
            let idx = upsert_gpu(snap, &key);
            if snap.gpus[idx].id != key {
                snap.gpus[idx].id = key.clone();
            }
            if snap.gpus[idx].bus_id.is_empty() {
                if let Some(bus) = normalize_bus(rest) {
                    snap.gpus[idx].bus_id = bus;
                }
            }
            if rest.len() <= 4 {
                if let Ok(n) = rest.parse::<u32>() {
                    snap.gpus[idx].index = Some(n);
                }
            }
            self.current = Some(idx);
            self.section = None;
            snap.last_perf_update = Some(Instant::now());
            snap.perf_alive = true;
            return;
        }

        // 2) Linha sem dois-pontos: cabecalho de secao ("Clocks Throttle Reasons").
        let Some((k, v)) = split_kv(content) else {
            self.section = Some((content.to_string(), indent));
            return;
        };

        // 3) Nivel raiz: metadados do driver / contagem de GPUs / novo ciclo.
        if indent == 0 {
            match canonical_key(k).as_str() {
                "driver_version" => {
                    snap.driver_version = v.to_string();
                    snap.cycles = snap.cycles.saturating_add(1);
                }
                "cuda_version" => snap.cuda_version = v.to_string(),
                "attached_gpus" => {
                    snap.attached_gpus = parse_float(v).map(|f| f as u32);
                }
                _ => {}
            }
            self.section = None;
            return;
        }

        let Some(idx) = self.current else { return };
        if idx >= snap.gpus.len() {
            return;
        }

        // Encerra a secao corrente quando a indentacao volta ao nivel da secao.
        if let Some((_, section_indent)) = self.section {
            if indent <= section_indent {
                self.section = None;
            }
        }

        // 4) Motivos de throttling: reconhecidos pelo NOME, independentemente da
        //    indentacao (funciona no formato "flat" e no formato aninhado).
        if let Some(spec) = spec_of(k) {
            let template = reason_template(spec.label);
            push_reason(&mut snap.gpus[idx].reasons, &template, v, indent);
            return;
        }
        if let Some((section_name, _)) = &self.section {
            let lower = section_name.to_ascii_lowercase();
            if lower.contains("reason") || lower.contains("thrott") {
                let template = reason_template(k);
                push_reason(&mut snap.gpus[idx].reasons, &template, v, indent);
                return;
            }
        }

        // 5) Identidade da GPU.
        match canonical_key(k).as_str() {
            "product_name" => snap.gpus[idx].name = v.to_string(),
            "product_brand" => snap.gpus[idx].brand = v.to_string(),
            "serial_number" => snap.gpus[idx].serial = v.to_string(),
            "vbios_version" => snap.gpus[idx].vbios = v.to_string(),
            "minor_number" => {
                if let Some(n) = parse_float(v) {
                    snap.gpus[idx].index = Some(n as u32);
                }
            }
            "bus_id" => {
                if let Some(bus) = normalize_bus(v) {
                    snap.gpus[idx].bus_id = bus;
                }
            }
            "performance_state" => snap.gpus[idx].perf_state = v.to_string(),
            _ => {}
        }

        // 6) Campos de telemetria porventura presentes no bloco PERFORMANCE.
        let section_lower = self
            .section
            .as_ref()
            .map(|(s, _)| s.to_ascii_lowercase())
            .unwrap_or_default();
        absorb_telemetry(&mut snap.gpus[idx], k, v, &section_lower);
    }
}

// ---------------------------------------------------------------------------
// Helpers de parsing
// ---------------------------------------------------------------------------

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// Separa "Chave : Valor" pelo PRIMEIRO dois-pontos (valores podem conter ':').
fn split_kv(line: &str) -> Option<(&str, &str)> {
    let i = line.find(':')?;
    let k = line[..i].trim();
    let v = line[i + 1..].trim();
    if k.is_empty() {
        return None;
    }
    Some((k, v))
}

/// Normaliza uma chave para comparacao estavel (minusculas, underscores).
fn canonical_key(raw: &str) -> String {
    raw.trim()
        .to_ascii_lowercase()
        .chars()
        .map(|c| if c.is_whitespace() || c == '-' || c == '_' { '_' } else { c })
        .collect()
}

/// Procura a especificacao canonica de um motivo de throttling.
fn spec_of(raw_label: &str) -> Option<&'static ReasonSpec> {
    let key = canonical_key(raw_label);
    SPECS.iter().find(|s| canonical_key(s.label) == key)
}

/// Converte identificadores PCI em chave canonica estavel.
/// Aceita "00000000:01:00.0" e "0000:01:00.0".
fn normalize_bus(raw: &str) -> Option<String> {
    let mut parts = raw.split(':');
    let domain = parts.next()?.trim();
    let bus = parts.next()?.trim();
    let devfn = parts.next()?.trim();
    if parts.next().is_some() {
        return None;
    }
    let domain_v = u32::from_str_radix(domain, 16).ok()?;
    let bus_v = u8::from_str_radix(bus, 16).ok()?;
    let mut devfn_parts = devfn.split('.');
    let dev = u8::from_str_radix(devfn_parts.next()?, 16).ok()?;
    let func = devfn_parts.next()?.trim().parse::<u8>().ok()?;
    if devfn_parts.next().is_some() {
        return None;
    }
    Some(format!("{domain_v:04x}:{bus_v:02x}:{dev:02x}.{func}"))
}

/// Chave de identificacao usada no vetor de GPUs.
fn gpu_key(rest: &str) -> String {
    normalize_bus(rest).unwrap_or_else(|| rest.to_string())
}

/// Interpreta o valor textual de um motivo ("Active", "Not Active", "N/A"...).
fn parse_reason_state(value: &str) -> ThrottleState {
    let low = value.to_ascii_lowercase();
    if low.is_empty() {
        return ThrottleState::Unknown;
    }
    if low.contains("n/a") || low.contains("not supported") {
        return ThrottleState::Unknown;
    }
    if low.contains("not active") || low.contains("inactive") {
        return ThrottleState::NotActive;
    }
    if low.contains("active") {
        return ThrottleState::Active;
    }
    ThrottleState::Unknown
}

/// Insere/atualiza um motivo na lista, sem duplicar chaves equivalentes.
fn push_reason(list: &mut Vec<Reason>, template: &ReasonTemplate, value: &str, indent: usize) {
    let key = canonical_key(&template.label);
    let state = parse_reason_state(value);
    let value = value.trim().to_string();

    if let Some(existing) = list.iter_mut().find(|r| canonical_key(&r.label) == key) {
        existing.state = state;
        existing.value = value;
        existing.indent = indent;
        return;
    }

    list.push(Reason {
        label: template.label.clone(),
        category: template.category,
        severity: template.severity,
        rank: template.rank,
        value,
        state,
        indent,
        active_streak: if state == ThrottleState::Active { 1 } else { 0 },
        active_count: if state == ThrottleState::Active { 1 } else { 0 },
    });
}

/// Absorve campos de telemetria que por ventura venham na saida "-q".
fn absorb_telemetry(gpu: &mut GpuState, key: &str, value: &str, section: &str) {
    let k = canonical_key(key);
    let n = parse_float(value);

    match k.as_str() {
        "gpu_current_temp" | "temperature_gpu" => gpu.telemetry.temp_c = n,
        "memory_current_temp" => gpu.telemetry.mem_temp_c = n,
        "gpu_slowdown_temp" | "gpu_slowdown_temp2" => gpu.telemetry.temp_slowdown_c = n,
        "gpu_shutdown_temp" => gpu.telemetry.temp_shutdown_c = n,
        "power_draw" | "power_usage" => gpu.telemetry.power_w = n,
        "power_limit" | "current_power_limit" | "enforced_power_limit" => {
            gpu.telemetry.power_limit_w = n
        }
        "fan_speed" => gpu.telemetry.fan_pct = n,
        _ => {}
    }

    let is_clocks = section.contains("clock")
        && !section.contains("throttle")
        && !section.contains("application")
        && !section.contains("policy");
    let is_max_clocks = is_clocks && section.contains("max");
    if is_clocks && !is_max_clocks {
        match k.as_str() {
            "sm" | "graphics" => gpu.telemetry.sm_clock_mhz = n,
            "memory" => gpu.telemetry.mem_clock_mhz = n,
            _ => {}
        }
    } else if is_max_clocks {
        match k.as_str() {
            "sm" | "graphics" => gpu.telemetry.sm_clock_max_mhz = n,
            _ => {}
        }
    }

    if section.contains("utilization") {
        match k.as_str() {
            "gpu" | "graphics" => gpu.telemetry.util_gpu = n,
            "memory" => gpu.telemetry.util_mem = n,
            _ => {}
        }
    }
    if section.contains("memory usage") || section.starts_with("fb memory") {
        match k.as_str() {
            "used" => gpu.telemetry.mem_used_mb = n,
            "total" => gpu.telemetry.mem_total_mb = n,
            _ => {}
        }
    }
}

/// Localiza ou cria o registro da GPU; devolve o indice do vetor.
///
/// Uma linha criada pelo coletor CSV (id no formato `q:N`) e ainda nao adotada e
/// reaproveitada, evitando duplicar a GPU na interface quando o coletor de
/// performance comeca a reportar o endereco PCI.
fn upsert_gpu(snap: &mut Snapshot, key: &str) -> usize {
    if let Some(pos) = snap.gpus.iter().position(|g| g.id == key) {
        snap.gpus[pos].roll_cycle();
        return pos;
    }

    if let Some(pos) = snap.gpus.iter().position(|g| g.id.starts_with("q:") && !g.adopted) {
        snap.gpus[pos].roll_cycle();
        snap.gpus[pos].adopted = true;
        snap.gpus[pos].id = key.to_string();
        return pos;
    }

    snap.gpus.push(GpuState::default());
    let pos = snap.gpus.len() - 1;
    snap.gpus[pos].id = key.to_string();
    if snap.gpus[pos].name.is_empty() {
        snap.gpus[pos].name = key.to_string();
    }
    pos
}

/// Ordena os motivos para exibicao (principais primeiro).
fn sort_reasons(list: &mut [Reason]) {
    list.sort_by(|a, b| {
        a.rank
            .cmp(&b.rank)
            .then_with(|| a.label.to_lowercase().cmp(&b.label.to_lowercase()))
    });
}

/// Localiza a GPU correspondente a uma linha do CSV de consulta.
fn find_gpu_for_index(snap: &Snapshot, index: Option<u32>, position: usize) -> Option<usize> {
    if let Some(idx) = index {
        if let Some(pos) = snap.gpus.iter().position(|g| g.index == Some(idx)) {
            return Some(pos);
        }
        if snap.gpus.len() == 1 {
            return Some(0);
        }
    }
    if position < snap.gpus.len() {
        return Some(position);
    }
    None
}

/// Hora local HH:MM:SS para o log.
fn clock_hms() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let days = (secs / 86_400) as i64;
    let rest = secs % 86_400;
    let (y, m, d) = civil_from_days(days);
    format!(
        "{:04}-{:02}-{:02} {:02}:{:02}:{:02}",
        y,
        m,
        d,
        rest / 3600,
        (rest % 3600) / 60,
        rest % 60
    )
}

/// Algoritmo de Howard Hinnant: dias desde 1970-01-01 -> (ano, mes, dia).
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

/// Converte a primeira quantidade numerica de um texto em f32.
fn parse_float(value: &str) -> Option<f32> {
    let mut first: Option<&str> = None;
    for (i, _) in value.char_indices() {
        let c = value.as_bytes()[i] as char;
        if c.is_ascii_digit() {
            first = Some(&value[i..]);
            break;
        }
    }
    let candidate = first?;
    let mut end = candidate.len();
    for (i, c) in candidate.char_indices().skip(1) {
        if c == '.' || c == ',' {
            end = i;
            break;
        }
        if !c.is_ascii_digit() {
            end = i;
            break;
        }
    }
    let normalized = candidate[..end].replace(',', ".");
    normalized.parse::<f32>().ok()
}

// ---------------------------------------------------------------------------
// Estado compartilhado
// ---------------------------------------------------------------------------

/// Estado compartilhado entre GUI e threads coletoras.
pub struct Shared {
    pub smi: String,
    pub stop: AtomicBool,
    pub state: Mutex<Snapshot>,
    pub perf_child: Mutex<Option<Child>>,
    pub query_child: Mutex<Option<Child>>,
    /// Nivel de campos do --query-gpu que funcionou por ultimo (0 = completo).
    pub query_tier: AtomicU8,
}

impl Shared {
    pub fn new(smi: &str) -> Self {
        Self {
            smi: smi.to_string(),
            stop: AtomicBool::new(false),
            state: Mutex::new(Snapshot::default()),
            perf_child: Mutex::new(None),
            query_child: Mutex::new(None),
            query_tier: AtomicU8::new(0),
        }
    }

    /// Marca o encerramento e derruba os subprocessos nvidia-smi.
    pub fn stop_all(&self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(mut child) = lock(&self.perf_child).take() {
            let _ = child.kill();
            let _ = child.wait();
        }
        if let Some(mut child) = lock(&self.query_child).take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }

    /// Acrescenta uma linha ao log interno (limite de memoria).
    pub fn log(&self, message: String) {
        let mut snap = lock(&self.state);
        snap.log.push_back(format!("[{}] {}", clock_hms(), message));
        while snap.log.len() > LOG_MAX {
            snap.log.pop_front();
        }
    }

    /// Registra erro evitando duplicatas consecutivas no log.
    pub fn log_error(&self, message: String) {
        let mut snap = lock(&self.state);
        let text = format!("[{}] {}", clock_hms(), message);
        if snap.log.back().map(|s| s == &text).unwrap_or(false) {
            return;
        }
        snap.log.push_back(text);
        while snap.log.len() > LOG_MAX {
            snap.log.pop_front();
        }
    }

    /// Copia imutavel do estado para a GUI.
    pub fn frame(&self) -> FrameView {
        let snap = lock(&self.state);
        FrameView {
            gpus: snap.gpus.clone(),
            driver_version: snap.driver_version.clone(),
            cuda_version: snap.cuda_version.clone(),
            attached_gpus: snap.attached_gpus,
            cycles: snap.cycles,
            uptime: snap.started.elapsed(),
            last_perf_update: snap.last_perf_update,
            last_query_update: snap.last_query_update,
            perf_alive: snap.perf_alive,
            query_alive: snap.query_alive,
            fatal: snap.fatal.clone(),
            log: snap.log.iter().cloned().collect(),
        }
    }
}

// ---------------------------------------------------------------------------
// Processo nvidia-smi
// ---------------------------------------------------------------------------

/// Descobre o executavel do nvidia-smi (respeita $NVIDIA_SMI).
fn resolve_smi() -> String {
    if let Ok(custom) = std::env::var("NVIDIA_SMI") {
        if !custom.trim().is_empty() {
            return custom;
        }
    }
    for candidate in ["/usr/bin/nvidia-smi", "/usr/nvidia/bin/nvidia-smi"] {
        if std::path::Path::new(candidate).exists() {
            return candidate.to_string();
        }
    }
    "nvidia-smi".to_string()
}

/// Cria um nvidia-smi com stdout/stderr capturados e locale neutro.
fn spawn_smi(program: &str, args: &[&str]) -> std::io::Result<Child> {
    let mut cmd = Command::new(program);
    cmd.args(args)
        .env("LC_ALL", "C")
        .env("LANG", "C")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    cmd.spawn()
}

/// Consome o stderr de um subprocesso em uma thread propria (evita deadlock de pipe).
fn drain_stderr(child: &mut Child) -> Option<std::thread::JoinHandle<String>> {
    let stderr = child.stderr.take()?;
    std::thread::Builder::new()
        .name("smi-stderr".to_string())
        .stack_size(128 * 1024)
        .spawn(move || {
            let mut text = String::new();
            for line in BufReader::new(stderr).lines() {
                match line {
                    Ok(l) => {
                        if !text.is_empty() {
                            text.push(' ');
                        }
                        text.push_str(l.trim());
                    }
                    Err(_) => break,
                }
            }
            text
        })
        .ok()
}

// ---------------------------------------------------------------------------
// Coletor principal: nvidia-smi -q -d PERFORMANCE -l 2 (streaming)
// ---------------------------------------------------------------------------

/// Thread que mantem o `nvidia-smi -q -d PERFORMANCE -l 2` vivo e faz streaming.
fn perf_collector(shared: Arc<Shared>) {
    let interval = (SAMPLE_INTERVAL_MS / 1000).max(1).to_string();
    let args = ["-q", "-d", "PERFORMANCE", "-l", interval.as_str()];
    let mut backoff = BACKOFF_MIN;

    while !shared.stop.load(Ordering::SeqCst) {
        let started = Instant::now();
        match spawn_smi(&shared.smi, &args) {
            Ok(mut child) => {
                let stderr_thread = drain_stderr(&mut child);
                {
                    let mut guard = lock(&shared.perf_child);
                    *guard = Some(child);
                }
                shared.log(format!(
                    "[coletor] {} {} iniciado (loop {} s)",
                    shared.smi,
                    args.join(" "),
                    interval
                ));
                backoff = BACKOFF_MIN;
                stream_perf(&shared);

                let status = {
                    let mut guard = lock(&shared.perf_child);
                    guard.take().map(|mut c| c.wait())
                };

                if let Some(handle) = stderr_thread {
                    if let Ok(message) = handle.join() {
                        let message = message.trim().to_string();
                        if !message.is_empty() {
                            shared.log_error(format!("[coletor] stderr: {message}"));
                        }
                    }
                }

                if shared.stop.load(Ordering::SeqCst) {
                    break;
                }

                // `status` e Option<io::Result<ExitStatus>>: precisa dos tres casos.
                let failed = match &status {
                    Some(Ok(s)) => !s.success(),
                    Some(Err(_)) => true,
                    None => true,
                };

                if failed || started.elapsed() < Duration::from_millis(300) {
                    let detail = match &status {
                        Some(Ok(s)) => format!("exit code {}", s.code().unwrap_or(-1)),
                        Some(Err(e)) => e.to_string(),
                        None => "processo encerrado sem retorno".to_string(),
                    };
                    shared.log_error(format!(
                        "[coletor] nvidia-smi terminou ({detail}). Nova tentativa em {} s.",
                        backoff.as_secs()
                    ));
                    std::thread::sleep(backoff);
                    backoff = (backoff * 2).min(BACKOFF_MAX);
                }
            }
            Err(e) => {
                shared.log_error(format!(
                    "[coletor] falha ao iniciar '{} {}': {e}. Nova tentativa em {} s.",
                    shared.smi,
                    args.join(" "),
                    backoff.as_secs()
                ));
                std::thread::sleep(backoff);
                backoff = (backoff * 2).min(BACKOFF_MAX);
            }
        }
    }
}

/// Le o stdout do processo em modo streaming (bloqueia ate o processo terminar).
fn stream_perf(shared: &Arc<Shared>) {
    let mut parser = PerfParser::new();
    let stdout = {
        let mut guard = lock(&shared.perf_child);          // <- "mut"
        guard.as_mut().and_then(|c| c.stdout.take())
    };
    let Some(stdout) = stdout else { return };

    let reader = BufReader::with_capacity(4096, stdout);
    for line in reader.lines() {
        if shared.stop.load(Ordering::SeqCst) {
            break;
        }
        match line {
            Ok(text) => {
                let mut snap = lock(&shared.state);
                parser.apply_line(&text, &mut snap);
            }
            Err(_) => break,
        }
    }
}

// ---------------------------------------------------------------------------
// Coletor complementar: nvidia-smi --query-gpu (temperatura/energia/clocks)
// ---------------------------------------------------------------------------

/// Extrai um numero de uma celula CSV (ignora "[N/A]", "[Not Supported]").
fn cell_num(cells: &[&str], i: usize) -> Option<f32> {
    let cell = cells.get(i)?.trim();
    if cell.is_empty() || cell.starts_with('[') {
        return None;
    }
    parse_float(cell)
}

/// Extrai um texto de uma celula CSV (ignora placeholders).
fn cell_txt(cells: &[&str], i: usize) -> Option<String> {
    let cell = cells.get(i)?.trim();
    if cell.is_empty() || cell == "[N/A]" || cell.starts_with('[') {
        return None;
    }
    Some(cell.to_string())
}

/// Colunas do CSV conforme as camadas de degradacao de campos.
struct QueryLayout {
    fields: &'static str,
    index: Option<usize>,
    bus: Option<usize>,
    name: Option<usize>,
    driver: Option<usize>,
    pstate: Option<usize>,
    temp: Option<usize>,
    util_gpu: Option<usize>,
    util_mem: Option<usize>,
    mem_used: Option<usize>,
    mem_total: Option<usize>,
    power: Option<usize>,
    power_limit: Option<usize>,
    sm_clock: Option<usize>,
    sm_max: Option<usize>,
    mem_clock: Option<usize>,
    fan: Option<usize>,
}

const LAYOUT_FULL: QueryLayout = QueryLayout {
    fields: QUERY_FIELDS_FULL,
    index: Some(0),
    bus: Some(1),
    name: Some(2),
    driver: Some(3),
    pstate: Some(4),
    temp: Some(5),
    util_gpu: Some(6),
    util_mem: Some(7),
    mem_used: Some(8),
    mem_total: Some(9),
    power: Some(10),
    power_limit: Some(11),
    sm_clock: Some(12),
    sm_max: Some(13),
    mem_clock: Some(14),
    fan: Some(15),
};

const LAYOUT_SAFE: QueryLayout = QueryLayout {
    fields: QUERY_FIELDS_SAFE,
    index: Some(0),
    bus: Some(1),
    name: Some(2),
    driver: Some(3),
    pstate: Some(4),
    temp: Some(5),
    util_gpu: Some(6),
    util_mem: Some(7),
    mem_used: Some(8),
    mem_total: Some(9),
    power: Some(10),
    power_limit: Some(11),
    sm_clock: None,
    sm_max: None,
    mem_clock: None,
    fan: None,
};

const LAYOUT_MIN: QueryLayout = QueryLayout {
    fields: QUERY_FIELDS_MIN,
    index: Some(0),
    bus: None,
    name: None,
    driver: None,
    pstate: Some(1),
    temp: Some(2),
    util_gpu: None,
    util_mem: None,
    mem_used: None,
    mem_total: None,
    power: None,
    power_limit: None,
    sm_clock: None,
    sm_max: None,
    mem_clock: None,
    fan: None,
};

fn layout_for(tier: u8) -> &'static QueryLayout {
    match tier {
        0 => &LAYOUT_FULL,
        1 => &LAYOUT_SAFE,
        _ => &LAYOUT_MIN,
    }
}

/// Aplica uma linha do CSV ao estado compartilhado.
fn apply_query_row(cells: &[&str], layout: &QueryLayout, snap: &mut Snapshot, position: usize) -> bool {
    let index = layout.index.and_then(|i| cell_num(cells, i)).map(|f| f as u32);

    let pos = match find_gpu_for_index(snap, index, position) {
        Some(p) => p,
        None => {
            if snap.gpus.iter().all(|g| g.id.starts_with("q:")) {
                let id = format!("q:{}", index.unwrap_or(position as u32));
                snap.gpus.push(GpuState::default());
                let p = snap.gpus.len() - 1;
                snap.gpus[p].id = id;
                p
            } else {
                return false;
            }
        }
    };

    if let Some(idx) = index {
        snap.gpus[pos].index = Some(idx);
    }
    if let Some(i) = layout.bus {
        if let Some(b) = cell_txt(cells, i) {
            if let Some(norm) = normalize_bus(&b) {
                snap.gpus[pos].bus_id = norm;
            }
        }
    }
    if let Some(i) = layout.name {
        if let Some(n) = cell_txt(cells, i) {
            if !n.contains("N/A") {
                snap.gpus[pos].name = n;
            }
        }
    }

    let t = &mut snap.gpus[pos].telemetry;
    if let Some(i) = layout.temp {
        if let Some(v) = cell_num(cells, i) {
            t.temp_c = Some(v);
        }
    }
    if let Some(i) = layout.util_gpu {
        if let Some(v) = cell_num(cells, i) {
            t.util_gpu = Some(v);
        }
    }
    if let Some(i) = layout.util_mem {
        if let Some(v) = cell_num(cells, i) {
            t.util_mem = Some(v);
        }
    }
    if let Some(i) = layout.mem_used {
        if let Some(v) = cell_num(cells, i) {
            t.mem_used_mb = Some(v);
        }
    }
    if let Some(i) = layout.mem_total {
        if let Some(v) = cell_num(cells, i) {
            t.mem_total_mb = Some(v);
        }
    }
    if let Some(i) = layout.power {
        if let Some(v) = cell_num(cells, i) {
            t.power_w = Some(v);
        }
    }
    if let Some(i) = layout.power_limit {
        if let Some(v) = cell_num(cells, i) {
            t.power_limit_w = Some(v);
        }
    }
    if let Some(i) = layout.sm_clock {
        if let Some(v) = cell_num(cells, i) {
            t.sm_clock_mhz = Some(v);
        }
    }
    if let Some(i) = layout.sm_max {
        if let Some(v) = cell_num(cells, i) {
            t.sm_clock_max_mhz = Some(v);
        }
    }
    if let Some(i) = layout.mem_clock {
        if let Some(v) = cell_num(cells, i) {
            t.mem_clock_mhz = Some(v);
        }
    }
    if let Some(v) = layout.fan.and_then(|i| cell_num(cells, i)) {
        t.fan_pct = Some(v);
    }
    if let Some(i) = layout.pstate {
        if let Some(p) = cell_txt(cells, i) {
            t.pstate = Some(p);
        }
    }

    if snap.driver_version.is_empty() {
        if let Some(i) = layout.driver {
            if let Some(d) = cell_txt(cells, i) {
                snap.driver_version = d;
            }
        }
    }

    let temp_val = snap.gpus[pos].telemetry.temp_c;
    let power_val = snap.gpus[pos].telemetry.power_w;
    push_history(&mut snap.gpus[pos].temp_history, temp_val);
    push_history(&mut snap.gpus[pos].power_history, power_val);

    let status = snap.gpus[pos].status(DEFAULT_TEMP_LIMIT);
    push_status_history(&mut snap.gpus[pos].status_history, status);
    snap.query_alive = true;
    snap.last_query_update = Some(Instant::now());
    true
}

fn push_history(list: &mut VecDeque<f32>, value: Option<f32>) {
    if let Some(v) = value {
        list.push_back(v);
        while list.len() > HISTORY_MAX {
            list.pop_front();
        }
    }
}

fn push_status_history(list: &mut VecDeque<GpuStatus>, value: GpuStatus) {
    list.push_back(value);
    while list.len() > HISTORY_MAX {
        list.pop_front();
    }
}

fn query_collector(shared: Arc<Shared>) {
    while !shared.stop.load(Ordering::SeqCst) {
        let tier = shared.query_tier.load(Ordering::Relaxed);

        let layout = layout_for(tier);
        match spawn_smi(
            &shared.smi,
            &["--query-gpu", layout.fields, "--format=csv,noheader,nounits"],
        ) {
            Ok(mut child) => {
                let stderr_thread = drain_stderr(&mut child);
                {
                    let mut guard = lock(&shared.query_child);
                    *guard = Some(child);
                }
                let output = {
                    let mut guard = lock(&shared.query_child);
                    guard.take().map(|child| child.wait_with_output())
                };
                let stderr_msg = stderr_thread.and_then(|h| h.join().ok()).unwrap_or_default();

                match output {
                    Some(Ok(out)) if out.status.success() => {
                        let text = String::from_utf8_lossy(&out.stdout).to_string();
                        // O lock de `state` e liberado antes de qualquer chamada a
                        // Shared::log/log_error (Mutex nao e reentrante).
                        let applied = {
                            let mut snap = lock(&shared.state);
                            let mut count = 0usize;
                            for (position, line) in text.lines().enumerate() {
                                if line.trim().is_empty() {
                                    continue;
                                }
                                let cells: Vec<&str> = line.split(',').collect();
                                if apply_query_row(&cells, layout, &mut snap, position) {
                                    count += 1;
                                }
                            }
                            count
                        };
                        let _ = applied;
                        let gpus = lock(&shared.state).gpus.len();
                        if gpus == 0 {
                            shared.log_error(
                                "[consulta] nenhuma GPU registrada; aguardando o coletor de performance."
                                    .to_string(),
                            );
                        }
                    }
                    Some(Ok(out)) => {
                        let code = out.status.code().unwrap_or(-1);
                        let detail = if stderr_msg.is_empty() {
                            format!("exit code {code}")
                        } else {
                            stderr_msg.clone()
                        };
                        if tier < 2 {
                            shared.query_tier.store(tier + 1, Ordering::Relaxed);
                            shared.log(format!(
                                "[consulta] campos nao suportados ({detail}); reduzindo para o nivel {}.",
                                tier + 1
                            ));
                        } else {
                            shared.log_error(format!(
                                "[consulta] falhou definitivamente ({detail})."
                            ));
                        }
                        std::thread::sleep(Duration::from_millis(SAMPLE_INTERVAL_MS));
                        continue;
                    }
                    Some(Err(e)) => {
                        shared.log_error(format!("[consulta] erro de execucao: {e}"));
                    }
                    None => {}
                }
            }
            Err(e) => {
                shared.log_error(format!("[consulta] falha ao iniciar nvidia-smi: {e}"));
            }
        }

        std::thread::sleep(Duration::from_millis(SAMPLE_INTERVAL_MS));
    }
}

fn start_collectors(shared: Arc<Shared>) -> Vec<std::thread::JoinHandle<()>> {
    let mut handles = Vec::new();
    let perf = Arc::clone(&shared);
    handles.push(
        std::thread::Builder::new()
            .name("perf-collector".to_string())
            .stack_size(512 * 1024)
            .spawn(move || perf_collector(perf))
            .expect("nao foi possivel criar a thread de coleta de performance"),
    );
    let query = Arc::clone(&shared);
    handles.push(
        std::thread::Builder::new()
            .name("query-collector".to_string())
            .stack_size(256 * 1024)
            .spawn(move || query_collector(query))
            .expect("nao foi possivel criar a thread de coleta de telemetria"),
    );
    handles
}


// ---------------------------------------------------------------------------
// Interface grafica (eframe / egui)
// ---------------------------------------------------------------------------

fn status_color(status: GpuStatus) -> egui::Color32 {
    match status {
        GpuStatus::Normal => egui::Color32::from_rgb(70, 200, 120),
        GpuStatus::Warning => egui::Color32::from_rgb(245, 180, 60),
        GpuStatus::Critical => egui::Color32::from_rgb(240, 70, 60),
        GpuStatus::SemDados => egui::Color32::from_gray(130),
    }
}

fn severity_color(severity: Severity) -> egui::Color32 {
    match severity {
        Severity::Critical => egui::Color32::from_rgb(255, 90, 70),
        Severity::Warning => egui::Color32::from_rgb(245, 180, 60),
        Severity::Info => egui::Color32::from_rgb(120, 190, 250),
    }
}

fn temp_color(temp: f32, limit: f32, slowdown: Option<f32>) -> egui::Color32 {
    if let Some(s) = slowdown {
        if temp >= s - 1.0 {
            return egui::Color32::from_rgb(255, 70, 60);
        }
    }
    if temp >= limit + 5.0 {
        return egui::Color32::from_rgb(250, 110, 70);
    }
    if temp >= limit {
        return egui::Color32::from_rgb(245, 180, 60);
    }
    egui::Color32::from_rgb(90, 200, 130)
}

/// Cor por categoria de motivo de throttling.
fn category_color(category: Category) -> egui::Color32 {
    match category {
        Category::Thermal => egui::Color32::from_rgb(255, 130, 90),
        Category::Power => egui::Color32::from_rgb(245, 180, 70),
        Category::Clock => egui::Color32::from_rgb(120, 190, 250),
        Category::Idle => egui::Color32::from_gray(150),
        Category::Outro => egui::Color32::from_rgb(190, 150, 230),
    }
}

/// Etiqueta colorida (usada para estados e categorias).
fn badge(ui: &mut egui::Ui, text: &str, color: egui::Color32) {
    let label = egui::RichText::new(text).strong().color(color).size(12.0);
    ui.add(egui::Label::new(label));
}

fn fmt_opt(value: Option<f32>, suffix: &str, decimals: u8) -> String {
    match value {
        Some(v) => format!("{:.*} {suffix}", decimals as usize, v),
        None => "-".to_string(),
    }
}

fn fmt_opt_i32(value: Option<f32>, suffix: &str) -> String {
    match value {
        Some(v) => format!("{v:.0} {suffix}"),
        None => "-".to_string(),
    }
}

/// Aplicacao principal.
pub struct App {
    shared: Arc<Shared>,
    view: FrameView,
    collapsed: HashMap<String, bool>,
    only_throttled: bool,
    only_active_reasons: bool,
    show_log: bool,
    temp_limit: f32,
    paused: bool,
}

impl App {
    pub fn new(shared: Arc<Shared>) -> Self {
        let view = shared.frame();
        Self {
            shared,
            view,
            collapsed: HashMap::new(),
            only_throttled: false,
            only_active_reasons: false,
            show_log: false,
            temp_limit: DEFAULT_TEMP_LIMIT,
            paused: false,
        }
    }

    /// Tempo decorrido desde um evento, em formato legivel.
    fn age(instant: Option<Instant>) -> String {
        match instant {
            Some(t) => format!("{} s", t.elapsed().as_secs()),
            None => "nunca".to_string(),
        }
    }

    /// Metrica rotulada com barra de progresso opcional.
    fn metric(
        ui: &mut egui::Ui,
        label: &str,
        value: impl AsRef<str>,
        fraction: Option<f32>,
        color: egui::Color32,
    ) {
        ui.horizontal(|ui| {
            ui.set_min_width(150.0);
            ui.label(egui::RichText::new(label).color(egui::Color32::from_gray(190)));
            ui.add_space(6.0);
            ui.label(egui::RichText::new(value.as_ref()).monospace().strong().size(12.0));

            if let Some(frac) = fraction {
                ui.add_space(8.0);
                ui.add(
                    egui::ProgressBar::new(frac.clamp(0.0, 1.0))
                        .desired_width(110.0)
                        .fill(color),
                );
            }
        });
    }

    /// Sparkline simples desenhado manualmente (sem dependencias extras).
    fn sparkline(ui: &mut egui::Ui, title: &str, samples: &[f32], color: egui::Color32) {
        let (rect, _) = ui.allocate_exact_size(
            egui::vec2(ui.available_width().min(320.0), SPARK_HEIGHT),
            egui::Sense::hover(),
        );
        ui.label(
            egui::RichText::new(title)
                .size(10.0)
                .color(egui::Color32::from_gray(150)),
        );
        let painter = ui.painter();
        let line_y = rect.bottom() - 1.0;
        painter.line_segment(
            [egui::pos2(rect.left(), line_y), egui::pos2(rect.right(), line_y)],
            egui::Stroke::new(1.0, egui::Color32::from_gray(60)),
        );

        if samples.len() >= 2 {
            let min = samples.iter().cloned().fold(f32::INFINITY, f32::min);
            let max = samples.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let span = (max - min).max(0.001);
            let width = rect.width();
            let height = rect.height();
            let step = width / (samples.len() - 1) as f32;
            for (i, s) in samples.iter().enumerate() {
                let x = rect.left() + i as f32 * step;
                let norm = (*s - min) / span;
                let y = rect.bottom() - norm * (height - 4.0) - 2.0;
                if i > 0 {
                    let px = rect.left() + (i - 1) as f32 * step;
                    let prev_norm = (samples[i - 1] - min) / span;
                    let py = rect.bottom() - prev_norm * (height - 4.0) - 2.0;
                    painter.line_segment(
                        [egui::pos2(px, py), egui::pos2(x, y)],
                        egui::Stroke::new(1.6, color),
                    );
                }
            }
        }
    }

    fn top_bar(&mut self, ui: &mut egui::Ui) {
        let gpus_len = self.view.gpus.len();
        let driver = if self.view.driver_version.is_empty() {
            "-".to_string()
        } else {
            self.view.driver_version.clone()
        };
        let cuda = self.view.cuda_version.clone();
        let cycles = self.view.cycles;
        let uptime_min = self.view.uptime.as_secs_f32() / 60.0;
        let perf_age = App::age(self.view.last_perf_update);
        let temp_age = App::age(self.view.last_query_update);
        let fatal = self.view.fatal.clone();
        let temp_limit = self.temp_limit;
        let worst = self
            .view
            .gpus
            .iter()
            .map(|g| g.status(temp_limit))
            .max()
            .unwrap_or(GpuStatus::SemDados);
        let (state_color, state_label) = if let Some(message) = &fatal {
            (
                egui::Color32::from_rgb(240, 70, 60),
                format!("ERRO: {message}"),
            )
        } else if !self.view.perf_alive {
            (
                egui::Color32::from_rgb(245, 180, 60),
                "COLETOR INICIANDO".to_string(),
            )
        } else {
            (status_color(worst), "COLETANDO".to_string())
        };

        ui.horizontal(|ui| {
            ui.add_space(4.0);
            ui.label(
                egui::RichText::new(APP_NAME)
                    .strong()
                    .size(15.0)
                    .color(egui::Color32::from_gray(235)),
            );
            ui.separator();

            badge(ui, &state_label, state_color);

            ui.separator();
            ui.label(egui::RichText::new(format!("GPUs: {gpus_len}")).monospace());
            ui.label(egui::RichText::new(format!("Driver: {driver}")).monospace());
            if !cuda.is_empty() {
                ui.label(egui::RichText::new(format!("CUDA: {cuda}")).monospace());
            }
            ui.label(
                egui::RichText::new(format!("Ciclos: {cycles} | Uptime: {uptime_min:.0} min"))
                    .monospace(),
            );
            ui.label(
                egui::RichText::new(format!("Performance: {perf_age}"))
                    .monospace()
                    .color(egui::Color32::from_gray(170)),
            );
            ui.label(
                egui::RichText::new(format!("Temperatura: {temp_age}"))
                    .monospace()
                    .color(egui::Color32::from_gray(170)),
            );
        });

        ui.horizontal(|ui| {
            ui.checkbox(&mut self.only_throttled, "Somente GPUs com throttling");
            ui.checkbox(&mut self.only_active_reasons, "Somente motivos ativos");
            ui.checkbox(&mut self.show_log, "Mostrar log do coletor");
            ui.add_space(10.0);
            ui.label(egui::RichText::new("Limite de alerta (°C):").color(egui::Color32::from_gray(190)));
            let mut limit = self.temp_limit;
            let resp = ui.add(
                egui::DragValue::new(&mut limit)
                    .range(50.0..=100.0)
                    .speed(0.5)
                    .suffix(" °C"),
            );
            if resp.changed() {
                self.temp_limit = limit;
            }
            ui.add_space(10.0);
            let freeze_label = if self.paused { "Retomar atualizacao" } else { "Congelar tela" };
            if ui.button(freeze_label).clicked() {
                self.paused = !self.paused;
            }
            if ui.button("Recarregar agora").clicked() {
                self.view = self.shared.frame();
            }
            ui.add_space(4.0);
            ui.label(
                egui::RichText::new(format!(
                    "fonte: {} -q -d PERFORMANCE -l {}",
                    self.shared.smi,
                    (SAMPLE_INTERVAL_MS / 1000).max(1)
                ))
                .size(10.0)
                .monospace()
                .color(egui::Color32::from_gray(140)),
            );
        });
    }

    fn log_panel(&mut self, ui: &mut egui::Ui) {
        ui.heading("Log do coletor");
        ui.add_space(4.0);
        egui::ScrollArea::vertical()
            .auto_shrink([false, true])
            .stick_to_bottom(true)
            .show(ui, |ui| {
                for line in &self.view.log {
                    ui.label(egui::RichText::new(line).monospace().size(11.0));
                }
            });
    }

    fn banner(&mut self, ui: &mut egui::Ui) {
        let critical: Vec<&GpuState> = self
            .view
            .gpus
            .iter()
            .filter(|g| g.status(self.temp_limit) == GpuStatus::Critical)
            .collect();
        if critical.is_empty() {
            return;
        }
        let names: Vec<String> = critical
            .iter()
            .map(|g| {
                if g.name.is_empty() {
                    g.id.clone()
                } else {
                    g.name.clone()
                }
            })
            .collect();
        let frame = egui::Frame::new()
            .fill(egui::Color32::from_rgb(70, 22, 22))
            .stroke(egui::Stroke::new(1.5, egui::Color32::from_rgb(255, 90, 70)))
            .corner_radius(egui::CornerRadius::same(8))
            .inner_margin(egui::Margin::same(8));
        frame.show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new("\u{1F525} THROTTLING ATIVO")
                        .strong()
                        .size(14.0)
                        .color(egui::Color32::from_rgb(255, 170, 140)),
                );
                ui.separator();
                ui.label(
                    egui::RichText::new(format!(
                        "Condicao extrema em: {}. Reducao de clocks em curso.",
                        names.join(", ")
                    ))
                    .color(egui::Color32::from_gray(235)),
                );
            });
        });
    }

    fn empty_state(&mut self, ui: &mut egui::Ui) {
        ui.add_space(40.0);
        ui.vertical_centered(|ui| {
            ui.label(
                egui::RichText::new(if self.shared.smi == "nvidia-smi" {
                    "nvidia-smi nao encontrado no PATH".to_string()
                } else {
                    format!("Nenhuma GPU reportada por '{}'", self.shared.smi)
                })
                .strong()
                .size(16.0),
            );
            ui.add_space(8.0);
            ui.label(
                egui::RichText::new(
                    "Verifique se o driver NVIDIA esta carregado e se o usuario tem acesso ao \
                     dispositivo.\nDefina NVIDIA_SMI=/caminho/para/nvidia-smi se o binario \
                     estiver fora do PATH.",
                )
                .color(egui::Color32::from_gray(170)),
            );
            ui.add_space(12.0);
            for line in &self.view.log {
                ui.label(egui::RichText::new(line).monospace().size(11.0));
            }
        });
    }

    fn gpu_card(&mut self, ui: &mut egui::Ui, gpu: &GpuState, position: usize) {
        let collapsed = self.collapsed.get(&gpu.id).copied().unwrap_or(false);
        let status = gpu.status(self.temp_limit);
        let border = match status {
            GpuStatus::Critical => egui::Color32::from_rgb(255, 90, 70),
            GpuStatus::Warning => egui::Color32::from_rgb(245, 180, 60),
            GpuStatus::Normal => egui::Color32::from_gray(58),
            GpuStatus::SemDados => egui::Color32::from_gray(80),
        };

        let frame = egui::Frame::new()
            .fill(egui::Color32::from_rgb(26, 28, 32))
            .stroke(egui::Stroke::new(
                if status > GpuStatus::Normal { 2.0 } else { 1.0 },
                border,
            ))
            .corner_radius(egui::CornerRadius::same(10))
            .inner_margin(egui::Margin::symmetric(10, 8));

        frame.show(ui, |ui| {
            ui.horizontal(|ui| {
                let arrow: &'static str = if collapsed { "\u{25B6}" } else { "\u{25BC}" };
                if ui
                    .small_button(arrow)
                    .on_hover_text("Expandir/recolher esta GPU")
                    .clicked()
                {
                    self.collapsed.insert(gpu.id.clone(), !collapsed);
                }

                let title = if gpu.name.is_empty() {
                    format!("GPU {}", position)
                } else {
                    gpu.name.clone()
                };
                ui.label(egui::RichText::new(title).strong().size(14.0));

                let ident = if gpu.bus_id.is_empty() {
                    gpu.id.clone()
                } else {
                    gpu.bus_id.clone()
                };
                ui.label(
                    egui::RichText::new(format!("[{ident}]"))
                        .monospace()
                        .size(11.0)
                        .color(egui::Color32::from_gray(150)),
                );

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    badge(ui, status.label(), status_color(status));
                });

                if gpu.thermal_active() {
                    ui.label(
                        egui::RichText::new("\u{1F525} THROTTLING TERMICO")
                            .strong()
                            .size(13.0)
                            .color(egui::Color32::from_rgb(255, 110, 80)),
                    );
                } else if gpu.power_active() {
                    ui.label(
                        egui::RichText::new("\u{26A1} LIMITADO POR ENERGIA")
                            .strong()
                            .size(13.0)
                            .color(egui::Color32::from_rgb(250, 190, 70)),
                    );
                }
            });

            if collapsed {
                return;
            }

            ui.add_space(4.0);
            ui.separator();
            ui.add_space(4.0);

            // Layout responsivo: em janelas largas, duas colunas; em
            // janelas estreitas, uma coluna (cada bloco ocupa a largura
            // disponível).
            if ui.available_width() > 600.0 {
                ui.columns(2, |cols| {
                    self.telemetry_column(&mut cols[0], gpu);
                    self.reasons_column(&mut cols[1], gpu);
                });
            } else {
                self.telemetry_column(ui, gpu);
                ui.add_space(6.0);
                self.reasons_column(ui, gpu);
            }

            let diagnostics = gpu.diagnostics();
            if !diagnostics.is_empty() {
                ui.add_space(4.0);
                ui.separator();
                ui.add_space(2.0);
                for text in diagnostics {
                    ui.label(
                        egui::RichText::new(format!("\u{2022} {text}"))
                            .size(11.5)
                            .color(egui::Color32::from_gray(215)),
                    );
                }
            }
        });
    }

    fn telemetry_column(&mut self, ui: &mut egui::Ui, gpu: &GpuState) {
        let t = &gpu.telemetry;
        let slowdown = t.temp_slowdown_c;
        let limit = self.temp_limit;

        // --- Temperatura com ênfase no valor (°C) ---
        ui.add_space(2.0);
        ui.label(egui::RichText::new("Temperatura").strong().size(13.0));
        ui.add(egui::Label::new(
            egui::RichText::new(
                match t.temp_c {
                    Some(v) => format!("{:.0} °C", v),
                    None => "n/d".to_string(),
                }
            )
            .strong()
            .size(18.0)
            .color(temp_color(t.temp_c.unwrap_or(0.0), limit, slowdown)),
        ));
        // Progress bar responsivo à largura disponível
        let width = ui.available_width().min(320.0);
        let frac = t
            .temp_c
            .map(|v| ((v - 20.0) / (limit.max(30.0) - 20.0)).clamp(0.0, 1.0))
            .unwrap_or(0.0);
        ui.add(
            egui::ProgressBar::new(frac)
                .desired_width(width)
                .fill(temp_color(t.temp_c.unwrap_or(0.0), limit, slowdown)),
        );

        // Marcas de limites (abaixo do progresso)
        let mut marks = Vec::new();
        if let Some(s) = slowdown {
            marks.push(format!("T.Limit {} °C", s));
        }
        if let Some(s) = t.temp_shutdown_c {
            marks.push(format!("Shutdown {} °C", s));
        }
        marks.push(format!("Alerta {:.0} °C", limit));
        ui.label(
            egui::RichText::new(marks.join(" | "))
                .size(10.0)
                .color(egui::Color32::from_gray(150)),
        );

        // --- Demais métricas (agora empilhadas verticalmente para caber) ---
        ui.add_space(6.0);
        App::metric(
            ui,
            "Potencia",
            &format!("{} / {}", fmt_opt(t.power_w, "W", 1), fmt_opt(t.power_limit_w, "W", 0)),
            None,
            egui::Color32::from_rgb(245, 180, 70),
        );
        App::metric(
            ui,
            "Uso GPU",
            &fmt_opt(t.util_gpu, "%", 0),
            None,
            egui::Color32::from_rgb(120, 190, 250),
        );
        App::metric(
            ui,
            "Uso Memoria",
            &format!(
                "{} / {} MiB",
                fmt_opt_i32(t.mem_used_mb, ""),
                fmt_opt_i32(t.mem_total_mb, "")
            ),
            None,
            egui::Color32::from_rgb(150, 140, 220),
        );
        App::metric(
            ui,
            "Clock SM",
            &format!(
                "{} MHz (max {})",
                fmt_opt_i32(t.sm_clock_mhz, ""),
                fmt_opt_i32(t.sm_clock_max_mhz, "")
            ),
            None,
            egui::Color32::from_rgb(90, 200, 130),
        );
        App::metric(
            ui,
            "Cooler",
            &fmt_opt(t.fan_pct, "%", 0),
            None,
            egui::Color32::from_gray(150),
        );

        // Sparklines (responsivas)
        let temps: Vec<f32> = gpu.temp_history.iter().copied().collect();
        App::sparkline(ui, "Temperatura (°C)", &temps, egui::Color32::from_rgb(255, 150, 90));
        let powers: Vec<f32> = gpu.power_history.iter().copied().collect();
        App::sparkline(ui, "Potencia (W)", &powers, egui::Color32::from_rgb(240, 200, 90));

        ui.add_space(4.0);
        ui.label(
            egui::RichText::new(format!(
                "Amostras: {} | Motivos: {}",
                gpu.samples,
                gpu.reasons.len()
            ))
            .size(10.0)
            .color(egui::Color32::from_gray(140)),
        );
    }

    fn reasons_column(&mut self, ui: &mut egui::Ui, gpu: &GpuState) {
        ui.label(
            egui::RichText::new("Clocks Throttle Reasons")
                .strong()
                .size(13.0)
                .color(egui::Color32::from_gray(230)),
        );

        // Número de colunas dinâmico com base na largura disponível
        let max_width = ui.available_width();
        let n_cols = if max_width < 400.0 { 2 } else if max_width < 700.0 { 3 } else { 4 };
        let col_count = n_cols.min(5);

        let base_indent = gpu.reasons.iter().map(|r| r.indent).min().unwrap_or(0);

        let col_count = col_count.max(1);
        egui::Grid::new(format!("reasons-{}", gpu.id))
            .num_columns(col_count)
            .striped(true)
            .spacing([14.0, 3.0])
            .show(ui, |ui| {
                // Cabeçalhos
                for header in ["Motivo", "Estado", "Categoria", "Valor", "Ciclos"] {
                    ui.label(egui::RichText::new(header).strong().size(11.0));
                }
                ui.end_row();

                // Linhas
                for r in &gpu.reasons {
                    let active = r.state == ThrottleState::Active;
                    let indent = r.indent.saturating_sub(base_indent);
                    let prefix = "  ".repeat((indent / 4).min(3));

                    let name_color = if active {
                        severity_color(r.severity)
                    } else {
                        egui::Color32::from_gray(185)
                    };
                    let name_text = egui::RichText::new(format!("{prefix}{}", r.label))
                        .color(name_color)
                        .size(11.0);
                    if active {
                        ui.label(name_text.strong());
                    } else {
                        ui.label(name_text);
                    }

                    let state_color = match r.state {
                        ThrottleState::Active => severity_color(r.severity),
                        ThrottleState::NotActive => egui::Color32::from_gray(90),
                        ThrottleState::Unknown => egui::Color32::from_gray(120),
                    };
                    let state_text = egui::RichText::new(format!("● {}", r.state.label()))
                        .color(state_color)
                        .size(11.0);
                    if active {
                        ui.label(state_text.strong());
                    } else {
                        ui.label(state_text);
                    }

                    ui.label(
                        egui::RichText::new(r.category.label())
                            .color(category_color(r.category))
                            .size(10.0),
                    );
                    ui.label(
                        egui::RichText::new(&r.value)
                            .monospace()
                            .size(10.0)
                            .color(egui::Color32::from_gray(160)),
                    );
                    ui.label(
                        egui::RichText::new(if active {
                            format!("seq: {} | total: {}", r.active_streak, r.active_count)
                        } else {
                            "-".to_string()
                        })
                        .monospace()
                        .size(10.0)
                        .color(egui::Color32::from_gray(160)),
                    );
                    ui.end_row();
                }
        });

        // Diagnósticos (mantidos)
        let diagnostics = gpu.diagnostics();
        if !diagnostics.is_empty() {
            ui.add_space(6.0);
            ui.separator();
            for d in diagnostics {
                ui.label(
                    egui::RichText::new(format!("• {d}"))
                        .size(11.0)
                        .color(egui::Color32::from_rgb(255, 170, 150)),
                );
            }
        } else if gpu.reasons.is_empty() {
            ui.add_space(6.0);
            ui.label(
                egui::RichText::new(
                    "Nenhum motivo de throttling reportado nesta leitura do nvidia-smi.",
                )
                .size(11.0)
                .color(egui::Color32::from_gray(150)),
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Impl eframe::App
// ---------------------------------------------------------------------------

impl eframe::App for App {
    /// No eframe 0.38 o metodo obrigatorio e `ui` (nao `update`), e os
    /// paineis recebem `&mut Ui` em vez de `&Context`.
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        if !self.paused {
            self.view = self.shared.frame();
        }

        // Barra superior
        egui::Panel::top("top_bar").show(ui, |ui| {
            self.top_bar(ui);
        });

        // Log do coletor (opcional)
        if self.show_log {
            egui::Panel::bottom("collector_log")
                .resizable(true)
                .show(ui, |ui| {
                    self.log_panel(ui);
                });
        }

        // Conteudo principal
        egui::CentralPanel::default().show(ui, |ui| {
            self.banner(ui);
            ui.add_space(4.0);

            egui::ScrollArea::vertical()
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    // Clone das referencias: o corpo do laco usa `&mut self`
                    // (gpu_card altera `self.collapsed`), o que nao pode
                    // coexistir com um iterador imutavel sobre `self.view`.
                    let gpus: Vec<GpuState> = self.view.gpus.clone();
                    for (position, gpu) in gpus.iter().enumerate() {
                        if self.only_throttled && !gpu.thermal_active() && !gpu.power_active() {
                            continue;
                        }
                        if self.only_active_reasons && gpu.active_reasons().is_empty() {
                            continue;
                        }
                        self.gpu_card(ui, gpu, position);
                        ui.add_space(6.0);
                    }

                    if self.view.gpus.is_empty() {
                        if self.view.gpus.is_empty() {
                            self.empty_state(ui);
                        }
                    }
                });
        });

        // Redesenha sozinho no ritmo da coleta (2 s) sem busy-loop de CPU.
        ui.ctx().request_repaint_after(UI_REPAINT);
    }
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

fn main() -> eframe::Result {
    let smi = resolve_smi();
    let shared = Arc::new(Shared::new(&smi));
    let handles = start_collectors(shared.clone());

    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title(APP_NAME)
            .with_inner_size([1280.0, 780.0])
            .with_min_inner_size([900.0, 500.0]),
        // NAO usar `renderer: eframe::Renderer::Glow`: a variante `Glow` so existe
        // com a feature "glow" habilitada. O padrao (wgpu) funciona em Wayland/KDE.
        ..Default::default()
    };

    // Clone do Arc antes da closure `move`: a closure consome `shared`,
    // mas `main` ainda precisa dele para sinalizar o encerramento ao final.
    let gui_shared = Arc::clone(&shared);
    let run = eframe::run_native(
        APP_NAME,
        options,
        Box::new(move |cc| {
            cc.egui_ctx.set_visuals(egui::Visuals::dark());
            Ok(Box::new(App::new(gui_shared.clone())))
        }),
    );

    // Garante o encerramento limpo das threads de coleta.
    shared.stop.store(true, Ordering::SeqCst);
    for handle in handles {
        let _ = handle.join();
    }
    run?;
    Ok(())
}
