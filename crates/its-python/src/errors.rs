use its_core::Error;
use pyo3::{create_exception, exceptions::PyException, prelude::*};

create_exception!(industrytslib_rs, IndustryTSError, PyException);

macro_rules! exceptions {
    ($($kind:ident),+) => {
        $(create_exception!(industrytslib_rs, $kind, IndustryTSError);)+
        pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
            m.add("IndustryTSError", m.py().get_type::<IndustryTSError>())?;
            $(m.add(stringify!($kind), m.py().get_type::<$kind>())?;)+
            Ok(())
        }
    };
}

exceptions!(
    ConfigurationError,
    DataSourceError,
    DataQualityError,
    ShapeError,
    ModelError,
    DeviceError,
    NumericalError,
    OptimizationError,
    ResourceError,
    CancelledError,
    TimeoutError
);

pub(crate) fn error(e: Error) -> PyErr {
    let message = e.to_string();
    let exception = match e.code {
        "cancelled" => CancelledError::new_err(message),
        "deadline_exceeded" => TimeoutError::new_err(message),
        "resource_exhausted" => ResourceError::new_err(message),
        "unsupported_device" => DeviceError::new_err(message),
        "invalid_shape" | "shape" | "shape_mismatch" => ShapeError::new_err(message),
        "invalid_config"
        | "invalid_toml"
        | "unknown_field"
        | "missing_field"
        | "invalid_type"
        | "conflict"
        | "unsupported_version"
        | "unknown_algorithm"
        | "invalid_search"
        | "copy_required"
        | "invalid_schema"
        | "invalid_scan"
        | "invalid_preprocess"
        | "unsupported_preprocess"
        | "unsupported_capability"
        | "invalid_monitoring"
        | "invalid_request"
        | "invalid_id"
        | "unknown_scenario"
        | "unknown_branch"
        | "invalid_scenario_branch"
        | "invalid_inputs"
        | "duplicate_id"
        | "unknown_label"
        | "invalid_label"
        | "missing_extension"
        | "missing_capability" => ConfigurationError::new_err(message),
        "invalid_source" | "decode_failed" | "version_changed" | "read_input" | "read_project"
        | "io" | "encode" | "decode" => DataSourceError::new_err(message),
        "candidate_insensitive"
        | "invalid_solver"
        | "invalid_response"
        | "invalid_dispatch"
        | "invalid_parameterization"
        | "invalid_tracking"
        | "invalid_basis"
        | "invalid_kpi"
        | "invalid_profile" => OptimizationError::new_err(message),
        "invalid_observation"
        | "invalid_time"
        | "invalid_data"
        | "invalid_dataset"
        | "empty_partition"
        | "sample_conflict"
        | "revision_conflict" => DataQualityError::new_err(message),
        "invalid_score" | "numerical_error" => NumericalError::new_err(message),
        "invalid_model" | "invalid_ridge" | "invalid_package" | "invalid_training"
        | "invalid_regression" | "invalid_ensemble" | "value_error" | "tensor_error"
        | "invalid_checkpoint" => ModelError::new_err(message),
        _ if e.origin == "its-opt" => OptimizationError::new_err(message),
        _ => IndustryTSError::new_err(message),
    };
    let attach = Python::attach(|py| -> PyResult<()> {
        let value = exception.value(py);
        value.setattr("code", e.code)?;
        value.setattr("field", e.field)?;
        value.setattr("origin", &e.origin)?;
        value.setattr("reason", e.reason)?;
        value.setattr("run_id", e.run_id.as_deref())?;
        value.setattr("batch_id", py.None())?;
        value.setattr("stats", py.None())?;
        value.setattr("stage", e.stage)
    });
    match attach {
        Ok(()) => exception,
        Err(cause) => cause,
    }
}
