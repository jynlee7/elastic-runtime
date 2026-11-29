//! The only `unsafe` in the pressure module: a libdispatch memory-pressure source.

use std::{ffi::c_void, io, ptr};

type DispatchSource = *mut c_void;
type DispatchQueue = *mut c_void;
type Function = extern "C" fn(*mut c_void);

/// `DISPATCH_MEMORYPRESSURE_NORMAL | WARN | CRITICAL` from `<dispatch/source.h>`.
const MASK_ALL: usize = 0x1 | 0x2 | 0x4;

/// Opaque `struct dispatch_source_type_s`; only its address is used.
#[repr(C)]
struct SourceType {
    _private: [u8; 0],
}

unsafe extern "C" {
    static _dispatch_source_type_memorypressure: SourceType;

    fn dispatch_get_global_queue(identifier: isize, flags: usize) -> DispatchQueue;
    fn dispatch_source_create(
        kind: *const SourceType,
        handle: usize,
        mask: usize,
        queue: DispatchQueue,
    ) -> DispatchSource;
    fn dispatch_set_context(object: DispatchSource, context: *mut c_void);
    fn dispatch_source_set_event_handler_f(source: DispatchSource, handler: Function);
    fn dispatch_source_set_cancel_handler_f(source: DispatchSource, handler: Function);
    fn dispatch_source_get_data(source: DispatchSource) -> usize;
    fn dispatch_resume(object: DispatchSource);
    fn dispatch_source_cancel(source: DispatchSource);
    fn dispatch_release(object: DispatchSource);
}

/// Lives from creation until the cancel handler runs, so the event handler never outlives it.
struct Context {
    handler: Box<dyn FnMut(usize) + Send>,
    source: DispatchSource,
}

extern "C" fn on_event(context: *mut c_void) {
    // SAFETY: `context` is the leaked `Box<Context>` set in `Source::new`. dispatch runs the
    // event handler serially and runs the cancel handler, which frees it, only after the last event.
    let context = unsafe { &mut *context.cast::<Context>() };
    // SAFETY: `source` is live while its handlers run.
    let data = unsafe { dispatch_source_get_data(context.source) };
    (context.handler)(data);
}

extern "C" fn on_cancel(context: *mut c_void) {
    // SAFETY: last use of the context leaked in `Source::new`; no event handler runs after this.
    drop(unsafe { Box::from_raw(context.cast::<Context>()) });
}

/// A running memory-pressure source. Dropping it cancels delivery.
pub struct Source(DispatchSource);

// SAFETY: dispatch objects may be cancelled and released from any thread.
unsafe impl Send for Source {}

impl Source {
    /// Calls `handler` with the event mask on a dispatch queue after pressure transitions. The mask
    /// ORs every transition since the last call, so it holds several bits when they coalesce.
    pub fn new(handler: impl FnMut(usize) + Send + 'static) -> io::Result<Self> {
        let context = Box::into_raw(Box::new(Context {
            handler: Box::new(handler),
            source: ptr::null_mut(),
        }));
        // SAFETY: the type symbol and global queue are process-lifetime; the source is not
        // resumed until its context and handlers are set.
        unsafe {
            let source = dispatch_source_create(
                &raw const _dispatch_source_type_memorypressure,
                0,
                MASK_ALL,
                dispatch_get_global_queue(0, 0),
            );
            if source.is_null() {
                drop(Box::from_raw(context));
                return Err(io::Error::other("dispatch_source_create failed"));
            }
            (*context).source = source;
            dispatch_set_context(source, context.cast());
            dispatch_source_set_event_handler_f(source, on_event);
            dispatch_source_set_cancel_handler_f(source, on_cancel);
            dispatch_resume(source);
            Ok(Self(source))
        }
    }
}

impl Drop for Source {
    fn drop(&mut self) {
        // SAFETY: we own one reference. The queue keeps the source alive until `on_cancel` runs.
        unsafe {
            dispatch_source_cancel(self.0);
            dispatch_release(self.0);
        }
    }
}
