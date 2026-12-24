//! Host side of VST3's `IParameterChanges`: the only way that a new parameter
//! value reaches a plugin's audio processor. Setting it on the edit controller
//! alone just moves the knob.

use std::ffi::c_void;

use super::vst3::{K_NO_INTERFACE, K_RESULT_FALSE, K_RESULT_OK, TResult, TUid, inline_uid};

const FUNKNOWN_IID: TUid = inline_uid(0x00000000, 0x00000000, 0xC0000000, 0x00000046);
const IPARAM_VALUE_QUEUE_IID: TUid = inline_uid(0x01263A18, 0xED074F6F, 0x98C9D356, 0x4686F9BA);
const IPARAMETER_CHANGES_IID: TUid = inline_uid(0xA4779663, 0x0BB64A56, 0xB44384A8, 0x466FEB9D);

#[repr(C)]
struct IParameterChangesVtbl {
    query_interface:
        unsafe extern "system" fn(*mut c_void, *const TUid, *mut *mut c_void) -> TResult,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
    get_parameter_count: unsafe extern "system" fn(*mut c_void) -> i32,
    get_parameter_data: unsafe extern "system" fn(*mut c_void, i32) -> *mut c_void,
    add_parameter_data: unsafe extern "system" fn(*mut c_void, *const u32, *mut i32) -> *mut c_void,
}

#[repr(C)]
struct IParamValueQueueVtbl {
    query_interface:
        unsafe extern "system" fn(*mut c_void, *const TUid, *mut *mut c_void) -> TResult,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
    get_parameter_id: unsafe extern "system" fn(*mut c_void) -> u32,
    get_point_count: unsafe extern "system" fn(*mut c_void) -> i32,
    get_point: unsafe extern "system" fn(*mut c_void, i32, *mut i32, *mut f64) -> TResult,
    add_point: unsafe extern "system" fn(*mut c_void, i32, f64, *mut i32) -> TResult,
}

static CHANGES_VTBL: IParameterChangesVtbl = IParameterChangesVtbl {
    query_interface: changes_query_interface,
    add_ref: keep_alive,
    release: keep_alive,
    get_parameter_count,
    get_parameter_data,
    add_parameter_data,
};

static QUEUE_VTBL: IParamValueQueueVtbl = IParamValueQueueVtbl {
    query_interface: queue_query_interface,
    add_ref: keep_alive,
    release: keep_alive,
    get_parameter_id,
    get_point_count,
    get_point,
    add_point,
};

/// One parameter's new value, applied at the start of the block.
#[repr(C)]
struct ParamValueQueue {
    vtbl: *const IParamValueQueueVtbl,
    id: u32,
    value: f64,
}

/// The parameters set since the last processed block.
///
/// Owned by the hosted plugin rather than reference-counted: the plugin may
/// only use it during the `process` call that it is passed to.
#[repr(C)]
pub(super) struct ParameterChanges {
    vtbl: *const IParameterChangesVtbl,
    queues: Vec<ParamValueQueue>,
}

impl ParameterChanges {
    /// Create an empty list that can take `capacity` parameters without
    /// allocating.
    pub(super) fn new(capacity: usize) -> Self {
        Self {
            vtbl: &CHANGES_VTBL,
            queues: Vec::with_capacity(capacity),
        }
    }

    /// Record a parameter's new normalized value, replacing an earlier one.
    pub(super) fn set(&mut self, id: u32, value: f64) {
        match self.queues.iter_mut().find(|queue| queue.id == id) {
            Some(queue) => queue.value = value,
            None => self.queues.push(ParamValueQueue {
                vtbl: &QUEUE_VTBL,
                id,
                value,
            }),
        }
    }

    /// Take over the values recorded in `other`.
    pub(super) fn append(&mut self, other: Self) {
        for queue in other.queues {
            self.set(queue.id, queue.value);
        }
    }

    pub(super) fn clear(&mut self) {
        self.queues.clear();
    }

    /// The `IParameterChanges*` to pass to a plugin, null if there are none.
    pub(super) fn as_interface(&mut self) -> *mut c_void {
        if self.queues.is_empty() {
            std::ptr::null_mut()
        } else {
            self as *mut Self as *mut c_void
        }
    }
}

unsafe extern "system" fn keep_alive(_this: *mut c_void) -> u32 {
    1
}

unsafe fn query(this: *mut c_void, iid: *const TUid, out: *mut *mut c_void, own: &TUid) -> TResult {
    unsafe {
        let known = *iid == FUNKNOWN_IID || *iid == *own;
        *out = if known { this } else { std::ptr::null_mut() };
        if known { K_RESULT_OK } else { K_NO_INTERFACE }
    }
}

unsafe extern "system" fn changes_query_interface(
    this: *mut c_void,
    iid: *const TUid,
    out: *mut *mut c_void,
) -> TResult {
    unsafe { query(this, iid, out, &IPARAMETER_CHANGES_IID) }
}

unsafe extern "system" fn get_parameter_count(this: *mut c_void) -> i32 {
    unsafe { (*(this as *const ParameterChanges)).queues.len() as i32 }
}

unsafe extern "system" fn get_parameter_data(this: *mut c_void, index: i32) -> *mut c_void {
    let changes = unsafe { &mut *(this as *mut ParameterChanges) };
    usize::try_from(index)
        .ok()
        .and_then(|index| changes.queues.get_mut(index))
        .map_or(std::ptr::null_mut(), |queue| {
            queue as *mut ParamValueQueue as *mut c_void
        })
}

/// This list is input to the plugin, which has nothing to add to it.
unsafe extern "system" fn add_parameter_data(
    _this: *mut c_void,
    _id: *const u32,
    _index: *mut i32,
) -> *mut c_void {
    std::ptr::null_mut()
}

unsafe extern "system" fn queue_query_interface(
    this: *mut c_void,
    iid: *const TUid,
    out: *mut *mut c_void,
) -> TResult {
    unsafe { query(this, iid, out, &IPARAM_VALUE_QUEUE_IID) }
}

unsafe extern "system" fn get_parameter_id(this: *mut c_void) -> u32 {
    unsafe { (*(this as *const ParamValueQueue)).id }
}

unsafe extern "system" fn get_point_count(_this: *mut c_void) -> i32 {
    1
}

unsafe extern "system" fn get_point(
    this: *mut c_void,
    index: i32,
    sample_offset: *mut i32,
    value: *mut f64,
) -> TResult {
    if index != 0 {
        return K_RESULT_FALSE;
    }
    unsafe {
        *sample_offset = 0;
        *value = (*(this as *const ParamValueQueue)).value;
    }
    K_RESULT_OK
}

unsafe extern "system" fn add_point(
    _this: *mut c_void,
    _sample_offset: i32,
    _value: f64,
    _index: *mut i32,
) -> TResult {
    K_RESULT_FALSE
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_plugin_reads_the_latest_values_through_the_interface() {
        let mut changes = ParameterChanges::new(2);
        assert!(changes.as_interface().is_null());
        changes.set(7, 0.1);
        changes.set(9, 0.5);
        changes.set(7, 0.75);

        let this = changes.as_interface();
        let mut seen = Vec::new();
        unsafe {
            let vtbl = *(this as *const *const IParameterChangesVtbl);
            for index in 0..((*vtbl).get_parameter_count)(this) {
                let queue = ((*vtbl).get_parameter_data)(this, index);
                let vtbl = *(queue as *const *const IParamValueQueueVtbl);
                let (mut offset, mut value) = (-1, 0.0);
                assert_eq!(((*vtbl).get_point_count)(queue), 1);
                let status = ((*vtbl).get_point)(queue, 0, &mut offset, &mut value);
                assert_eq!((status, offset), (K_RESULT_OK, 0));
                seen.push((((*vtbl).get_parameter_id)(queue), value));
            }
            assert!(((*vtbl).get_parameter_data)(this, 2).is_null());
            assert!(((*vtbl).get_parameter_data)(this, -1).is_null());
        }
        assert_eq!(seen, [(7, 0.75), (9, 0.5)]);

        changes.clear();
        assert!(changes.as_interface().is_null());
    }
}
