pub mod transformer;
pub mod quant;
use std::fmt;
use std::fs::File;
use std::io::{self, BufReader, Read};
use std::path::Path;

#[derive(Debug)]
pub enum GgufError {
    Io(io::Error),
    InvalidMagic([u8; 4]),
    UnsupportedValueType(u32),
    InvalidUtf8,
}

impl From<io::Error> for GgufError {
    fn from(err: io::Error) -> Self {
        GgufError::Io(err)
    }
}

impl fmt::Display for GgufError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GgufError::Io(e) => write!(f, "I/O error: {e}"),
            GgufError::InvalidMagic(m) => write!(f, "Not a GGUF file (magic: {m:?})"),
            GgufError::UnsupportedValueType(t) => write!(f, "Unsupported GGUF value type: {t}"),
            GgufError::InvalidUtf8 => write!(f, "Invalid UTF-8 string in GGUF metadata"),
        }
    }
}

impl std::error::Error for GgufError {}

#[derive(Debug, Clone, PartialEq)]
pub struct GgufHeader {
    pub version: u32,
    pub tensor_count: u64,
    pub metadata_kv_count: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub enum MetadataValue {
    Uint8(u8),
    Int8(i8),
    Uint16(u16),
    Int16(i16),
    Uint32(u32),
    Int32(i32),
    Float32(f32),
    Bool(bool),
    String(String),
    Uint64(u64),
    Int64(i64),
    Float64(f64),
    Array { elem_type: u32, len: u64 },
}

impl MetadataValue {
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            MetadataValue::Uint8(v) => Some(v as u64),
            MetadataValue::Uint16(v) => Some(v as u64),
            MetadataValue::Uint32(v) => Some(v as u64),
            MetadataValue::Uint64(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            MetadataValue::String(s) => Some(s.as_str()),
            _ => None,
        }
    }
}

impl fmt::Display for MetadataValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MetadataValue::Uint8(v) => write!(f, "{v}"),
            MetadataValue::Int8(v) => write!(f, "{v}"),
            MetadataValue::Uint16(v) => write!(f, "{v}"),
            MetadataValue::Int16(v) => write!(f, "{v}"),
            MetadataValue::Uint32(v) => write!(f, "{v}"),
            MetadataValue::Int32(v) => write!(f, "{v}"),
            MetadataValue::Float32(v) => write!(f, "{v}"),
            MetadataValue::Bool(v) => write!(f, "{v}"),
            MetadataValue::String(v) => write!(f, "{v}"),
            MetadataValue::Uint64(v) => write!(f, "{v}"),
            MetadataValue::Int64(v) => write!(f, "{v}"),
            MetadataValue::Float64(v) => write!(f, "{v}"),
            MetadataValue::Array { elem_type, len } => {
                write!(f, "[Array of type={elem_type}, len={len}]")
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct TensorInfo {
    pub name: String,
    pub dimensions: Vec<u64>,
    pub ggml_type: u32,
    pub type_name: &'static str,
    pub byte_size: u64,
    pub offset: u64,
}

#[derive(Debug, Clone)]
pub struct GgufSummary {
    pub header: GgufHeader,
    pub metadata: Vec<(String, MetadataValue)>,
    pub tensors: Vec<TensorInfo>,
}

impl GgufSummary {
    pub fn get_meta(&self, key: &str) -> Option<&MetadataValue> {
        self.metadata.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    pub fn total_tensor_bytes(&self) -> u64 {
        self.tensors.iter().map(|t| t.byte_size).sum()
    }

    pub fn estimate_kv_cache_bytes(&self, n_ctx: u64) -> Option<u64> {
        let arch = self.get_meta("general.architecture")?.as_str()?;
        let layers = self.get_meta(&format!("{arch}.block_count"))?.as_u64()?;
        let embd = self.get_meta(&format!("{arch}.embedding_length"))?.as_u64()?;
        let heads = self.get_meta(&format!("{arch}.attention.head_count"))?.as_u64()?;
        let kv_heads = self
            .get_meta(&format!("{arch}.attention.head_count_kv"))
            .and_then(|v| v.as_u64())
            .unwrap_or(heads);

        let head_dim = embd / heads.max(1);
        // 2 tensors (K + V) * layers * kv_heads * head_dim * n_ctx * 2 bytes (FP16)
        Some(2 * layers * kv_heads * head_dim * n_ctx * 2)
    }

    pub fn estimate_total_ram_bytes(&self, n_ctx: u64) -> u64 {
        let weights = self.total_tensor_bytes();
        let kv_cache = self.estimate_kv_cache_bytes(n_ctx).unwrap_or(0);
        let runtime_overhead = 250 * 1024 * 1024; // ~250 MB for compute buffers + runtime
        weights + kv_cache + runtime_overhead
    }
}

/// Returns (type_name, block_size_elements, bytes_per_block) from the GGML spec.
pub fn ggml_type_info(ggml_type: u32) -> (&'static str, u64, u64) {
    match ggml_type {
        0 => ("F32", 1, 4),
        1 => ("F16", 1, 2),
        2 => ("Q4_0", 32, 18),
        3 => ("Q4_1", 32, 20),
        6 => ("Q5_0", 32, 22),
        7 => ("Q5_1", 32, 24),
        8 => ("Q8_0", 32, 34),
        9 => ("Q8_1", 32, 36),
        10 => ("Q2_K", 256, 84),
        11 => ("Q3_K", 256, 110),
        12 => ("Q4_K", 256, 144),
        13 => ("Q5_K", 256, 176),
        14 => ("Q6_K", 256, 210),
        15 => ("Q8_K", 256, 292),
        16 => ("IQ2_XXS", 256, 66),
        17 => ("IQ2_XS", 256, 74),
        18 => ("IQ3_XXS", 256, 98),
        19 => ("IQ1_S", 256, 50),
        20 => ("IQ4_NL", 32, 18),
        21 => ("IQ3_S", 256, 110),
        22 => ("IQ2_S", 256, 82),
        23 => ("IQ4_XS", 256, 136),
        24 => ("I8", 1, 1),
        25 => ("I16", 1, 2),
        26 => ("I32", 1, 4),
        27 => ("I64", 1, 8),
        28 => ("F64", 1, 8),
        29 => ("IQ1_M", 256, 56),
        30 => ("BF16", 1, 2),
        _ => ("UNKNOWN", 1, 0),
    }
}

pub fn inspect_file<P: AsRef<Path>>(path: P) -> Result<GgufSummary, GgufError> {
    let file = File::open(path)?;
    let mut reader = BufReader::new(file);
    inspect_reader(&mut reader)
}

pub fn inspect_reader<R: Read>(reader: &mut R) -> Result<GgufSummary, GgufError> {
    let mut magic = [0u8; 4];
    reader.read_exact(&mut magic)?;
    if &magic != b"GGUF" {
        return Err(GgufError::InvalidMagic(magic));
    }

    let version = read_u32(reader)?;
    let tensor_count = read_u64(reader)?;
    let metadata_kv_count = read_u64(reader)?;

    let mut metadata = Vec::with_capacity(metadata_kv_count.min(256) as usize);
    for _ in 0..metadata_kv_count {
        let key = read_string(reader)?;
        let value_type = read_u32(reader)?;
        let value = read_value(reader, value_type)?;
        metadata.push((key, value));
    }

    let mut tensors = Vec::with_capacity(tensor_count.min(2048) as usize);
    for _ in 0..tensor_count {
        let name = read_string(reader)?;
        let n_dims = read_u32(reader)?;
        let mut dimensions = Vec::with_capacity(n_dims as usize);
        for _ in 0..n_dims {
            dimensions.push(read_u64(reader)?);
        }
        let ggml_type = read_u32(reader)?;
        let offset = read_u64(reader)?;

        let (type_name, block_size, type_bytes) = ggml_type_info(ggml_type);
        let n_elements: u64 = if dimensions.is_empty() {
            0
        } else {
            dimensions.iter().product()
        };
        let byte_size = n_elements.div_ceil(block_size) * type_bytes;

        tensors.push(TensorInfo {
            name,
            dimensions,
            ggml_type,
            type_name,
            byte_size,
            offset,
        });
    }

    Ok(GgufSummary {
        header: GgufHeader {
            version,
            tensor_count,
            metadata_kv_count,
        },
        metadata,
        tensors,
    })
}

fn read_u8<R: Read>(r: &mut R) -> Result<u8, GgufError> {
    let mut buf = [0u8; 1];
    r.read_exact(&mut buf)?;
    Ok(buf[0])
}

fn read_i8<R: Read>(r: &mut R) -> Result<i8, GgufError> {
    Ok(read_u8(r)? as i8)
}

fn read_u16<R: Read>(r: &mut R) -> Result<u16, GgufError> {
    let mut buf = [0u8; 2];
    r.read_exact(&mut buf)?;
    Ok(u16::from_le_bytes(buf))
}

fn read_i16<R: Read>(r: &mut R) -> Result<i16, GgufError> {
    let mut buf = [0u8; 2];
    r.read_exact(&mut buf)?;
    Ok(i16::from_le_bytes(buf))
}

fn read_u32<R: Read>(r: &mut R) -> Result<u32, GgufError> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf)?;
    Ok(u32::from_le_bytes(buf))
}

fn read_i32<R: Read>(r: &mut R) -> Result<i32, GgufError> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf)?;
    Ok(i32::from_le_bytes(buf))
}

fn read_u64<R: Read>(r: &mut R) -> Result<u64, GgufError> {
    let mut buf = [0u8; 8];
    r.read_exact(&mut buf)?;
    Ok(u64::from_le_bytes(buf))
}

fn read_i64<R: Read>(r: &mut R) -> Result<i64, GgufError> {
    let mut buf = [0u8; 8];
    r.read_exact(&mut buf)?;
    Ok(i64::from_le_bytes(buf))
}

fn read_f32<R: Read>(r: &mut R) -> Result<f32, GgufError> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf)?;
    Ok(f32::from_le_bytes(buf))
}

fn read_f64<R: Read>(r: &mut R) -> Result<f64, GgufError> {
    let mut buf = [0u8; 8];
    r.read_exact(&mut buf)?;
    Ok(f64::from_le_bytes(buf))
}

fn read_string<R: Read>(r: &mut R) -> Result<String, GgufError> {
    let len = read_u64(r)? as usize;
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)?;
    String::from_utf8(buf).map_err(|_| GgufError::InvalidUtf8)
}

fn read_value<R: Read>(r: &mut R, value_type: u32) -> Result<MetadataValue, GgufError> {
    match value_type {
        0 => Ok(MetadataValue::Uint8(read_u8(r)?)),
        1 => Ok(MetadataValue::Int8(read_i8(r)?)),
        2 => Ok(MetadataValue::Uint16(read_u16(r)?)),
        3 => Ok(MetadataValue::Int16(read_i16(r)?)),
        4 => Ok(MetadataValue::Uint32(read_u32(r)?)),
        5 => Ok(MetadataValue::Int32(read_i32(r)?)),
        6 => Ok(MetadataValue::Float32(read_f32(r)?)),
        7 => Ok(MetadataValue::Bool(read_u8(r)? != 0)),
        8 => Ok(MetadataValue::String(read_string(r)?)),
        9 => {
            let elem_type = read_u32(r)?;
            let len = read_u64(r)?;
            for _ in 0..len {
                skip_value(r, elem_type)?;
            }
            Ok(MetadataValue::Array { elem_type, len })
        }
        10 => Ok(MetadataValue::Uint64(read_u64(r)?)),
        11 => Ok(MetadataValue::Int64(read_i64(r)?)),
        12 => Ok(MetadataValue::Float64(read_f64(r)?)),
        other => Err(GgufError::UnsupportedValueType(other)),
    }
}

fn skip_value<R: Read>(r: &mut R, value_type: u32) -> Result<(), GgufError> {
    match value_type {
        0 | 1 | 7 => {
            let mut b = [0u8; 1];
            r.read_exact(&mut b)?;
        }
        2 | 3 => {
            let mut b = [0u8; 2];
            r.read_exact(&mut b)?;
        }
        4 | 5 | 6 => {
            let mut b = [0u8; 4];
            r.read_exact(&mut b)?;
        }
        10 | 11 | 12 => {
            let mut b = [0u8; 8];
            r.read_exact(&mut b)?;
        }
        8 => {
            let len = read_u64(r)?;
            io::copy(&mut r.by_ref().take(len), &mut io::sink())?;
        }
        9 => {
            let elem_type = read_u32(r)?;
            let len = read_u64(r)?;
            for _ in 0..len {
                skip_value(r, elem_type)?;
            }
        }
        other => return Err(GgufError::UnsupportedValueType(other)),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn rejects_invalid_magic() {
        let mut cursor = Cursor::new(b"NOPE\x03\x00\x00\x00");
        let err = inspect_reader(&mut cursor).unwrap_err();
        assert!(matches!(err, GgufError::InvalidMagic(_)));
    }

    #[test]
    fn parses_synthetic_gguf_header_and_metadata() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"GGUF");
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.extend_from_slice(&2u64.to_le_bytes());

        let k1 = b"general.name";
        bytes.extend_from_slice(&(k1.len() as u64).to_le_bytes());
        bytes.extend_from_slice(k1);
        bytes.extend_from_slice(&8u32.to_le_bytes());
        let v1 = b"tiny-test";
        bytes.extend_from_slice(&(v1.len() as u64).to_le_bytes());
        bytes.extend_from_slice(v1);

        let k2 = b"demo.layers";
        bytes.extend_from_slice(&(k2.len() as u64).to_le_bytes());
        bytes.extend_from_slice(k2);
        bytes.extend_from_slice(&4u32.to_le_bytes());
        bytes.extend_from_slice(&24u32.to_le_bytes());

        let summary = inspect_reader(&mut Cursor::new(bytes)).expect("should parse GGUF");
        assert_eq!(summary.header.version, 3);
        assert_eq!(summary.metadata.len(), 2);
        assert_eq!(summary.metadata[0].1, MetadataValue::String("tiny-test".into()));
        assert_eq!(summary.metadata[1].1, MetadataValue::Uint32(24));
    }

    #[test]
    fn parses_tensor_headers_and_estimates_bytes() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"GGUF");
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&1u64.to_le_bytes()); // 1 tensor
        bytes.extend_from_slice(&0u64.to_le_bytes()); // 0 metadata

        // Tensor: "blk.0.attn_q.weight", dims [896, 256], type 12 (Q4_K), offset 0
        let name = b"blk.0.attn_q.weight";
        bytes.extend_from_slice(&(name.len() as u64).to_le_bytes());
        bytes.extend_from_slice(name);
        bytes.extend_from_slice(&2u32.to_le_bytes());
        bytes.extend_from_slice(&896u64.to_le_bytes());
        bytes.extend_from_slice(&256u64.to_le_bytes());
        bytes.extend_from_slice(&12u32.to_le_bytes()); // Q4_K (256 elems = 144 bytes)
        bytes.extend_from_slice(&0u64.to_le_bytes());

        let summary = inspect_reader(&mut Cursor::new(bytes)).expect("should parse tensor");
        assert_eq!(summary.tensors.len(), 1);
        assert_eq!(summary.tensors[0].type_name, "Q4_K");
        assert_eq!(summary.total_tensor_bytes(), 896 * 144);
    }
}

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

#[pyfunction]
#[pyo3(signature = (path, n_ctx = 1024))]
fn inspect_gguf<'py>(
    py: Python<'py>,
    path: &str,
    n_ctx: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let summary = inspect_file(path)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;

    let to_mb = |b: u64| (b as f64 / (1024.0 * 1024.0) * 100.0).round() / 100.0;

    let dict = PyDict::new(py);
    dict.set_item("version", summary.header.version)?;
    dict.set_item("tensor_count", summary.header.tensor_count)?;
    dict.set_item("metadata_count", summary.header.metadata_kv_count)?;
    dict.set_item(
        "architecture",
        summary.get_meta("general.architecture").and_then(|v| v.as_str()),
    )?;
    dict.set_item(
        "name",
        summary.get_meta("general.name").and_then(|v| v.as_str()),
    )?;
    dict.set_item("weights_mb", to_mb(summary.total_tensor_bytes()))?;
    dict.set_item(
        "kv_cache_mb",
        to_mb(summary.estimate_kv_cache_bytes(n_ctx).unwrap_or(0)),
    )?;
    dict.set_item("total_ram_mb", to_mb(summary.estimate_total_ram_bytes(n_ctx)))?;

    Ok(dict)
}

#[pymodule]
fn gguf_inspector(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(inspect_gguf, m)?)?;
    Ok(())
}
