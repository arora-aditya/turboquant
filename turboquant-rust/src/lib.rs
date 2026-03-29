pub mod rotation;
pub mod lloyd_max;
pub mod quantizer;
pub mod qjl;
pub mod kv_cache;

use pyo3::prelude::*;
use kv_cache::TurboQuantKVCache;

#[pymodule]
fn turboquant(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<TurboQuantKVCache>()?;
    Ok(())
}
