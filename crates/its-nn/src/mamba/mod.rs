//! Mamba-1 选择性扫描、因果深度卷积、位置编码、嵌入、分解与注意力编码器原语（#22）。

pub mod block;
pub mod layers;
pub mod scan;

pub use block::{MambaBlock, MambaBlockConfig, MambaBlockOutput};
pub use layers::{
    DataEmbedding, FullAttentionEncoder, FullAttentionEncoderLayer, LayerNorm, SeriesDecomp,
    SimpleRmsNorm, circular_conv1d_k3_f32, sinusoidal_pe_1ld, sinusoidal_pe_l1d,
};
pub use scan::{ScanOutput, selective_scan_f32, sigmoid_f32, silu_f32, softplus_f32};
