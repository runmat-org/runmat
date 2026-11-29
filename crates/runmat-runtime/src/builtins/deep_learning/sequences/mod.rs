mod combvec;
mod minibatch_queue;
mod pad;
mod progress_monitor;
mod sample_data;

#[cfg(target_arch = "wasm32")]
pub(crate) use progress_monitor::{
    __runmat_wasm_register_builtin_export_plot_as_image_builtin,
    __runmat_wasm_register_builtin_group_sub_plot_builtin,
    __runmat_wasm_register_builtin_monitor_yscale_builtin,
    __runmat_wasm_register_builtin_record_metrics_builtin,
    __runmat_wasm_register_builtin_set_info_builtin,
    __runmat_wasm_register_builtin_set_metrics_builtin,
    __runmat_wasm_register_builtin_set_progress_builtin,
    __runmat_wasm_register_builtin_set_status_builtin,
    __runmat_wasm_register_builtin_set_visible_builtin,
    __runmat_wasm_register_builtin_set_xlabel_builtin,
    __runmat_wasm_register_builtin_stop_callback_builtin,
    __runmat_wasm_register_builtin_training_progress_monitor_builtin,
    __runmat_wasm_register_builtin_update_info_builtin,
};
#[cfg(target_arch = "wasm32")]
pub(crate) use sample_data::__runmat_wasm_register_builtin_digit_train_4d_array_data_builtin;

#[cfg(target_arch = "wasm32")]
pub(crate) use minibatch_queue::{
    __runmat_wasm_register_builtin_minibatchqueue_builtin,
    __runmat_wasm_register_builtin_minibatchqueue_hasdata_builtin,
    __runmat_wasm_register_builtin_minibatchqueue_next_builtin,
    __runmat_wasm_register_builtin_minibatchqueue_partition_builtin,
    __runmat_wasm_register_builtin_minibatchqueue_reset_builtin,
    __runmat_wasm_register_builtin_minibatchqueue_shuffle_builtin,
};

#[cfg(target_arch = "wasm32")]
pub(crate) use combvec::__runmat_wasm_register_builtin_combvec_builtin;
#[cfg(test)]
pub(super) use combvec::combvec_builtin;
#[cfg(target_arch = "wasm32")]
pub(crate) use pad::__runmat_wasm_register_builtin_padsequences_builtin;
#[cfg(test)]
pub(super) use pad::padsequences_builtin;
#[cfg(test)]
pub(super) use pad::SequenceLength;
