//! The 23 flat `XTaskQueue*` / `XAsync*` exports: registered directly from `biscuit_os::task` (`extern "system"`,
//! signatures as in `libHttpClient` `XTaskQueue.h`, `XAsync.h`, `XAsyncProvider.h` [A]).

use biscuit_os::task as t;

pub(crate) fn exports() -> [(&'static str, usize); 23] {
    [
        ("XTaskQueueCreate", t::XTaskQueueCreate as *const () as usize),
        ("XTaskQueueCreateComposite", t::XTaskQueueCreateComposite as *const () as usize),
        ("XTaskQueueGetPort", t::XTaskQueueGetPort as *const () as usize),
        ("XTaskQueueDuplicateHandle", t::XTaskQueueDuplicateHandle as *const () as usize),
        ("XTaskQueueDispatch", t::XTaskQueueDispatch as *const () as usize),
        ("XTaskQueueCloseHandle", t::XTaskQueueCloseHandle as *const () as usize),
        ("XTaskQueueTerminate", t::XTaskQueueTerminate as *const () as usize),
        ("XTaskQueueSubmitCallback", t::XTaskQueueSubmitCallback as *const () as usize),
        ("XTaskQueueSubmitDelayedCallback", t::XTaskQueueSubmitDelayedCallback as *const () as usize),
        ("XTaskQueueRegisterWaiter", t::XTaskQueueRegisterWaiter as *const () as usize),
        ("XTaskQueueUnregisterWaiter", t::XTaskQueueUnregisterWaiter as *const () as usize),
        ("XTaskQueueRegisterMonitor", t::XTaskQueueRegisterMonitor as *const () as usize),
        ("XTaskQueueUnregisterMonitor", t::XTaskQueueUnregisterMonitor as *const () as usize),
        ("XTaskQueueGetCurrentProcessTaskQueue", t::XTaskQueueGetCurrentProcessTaskQueue as *const () as usize),
        ("XTaskQueueSetCurrentProcessTaskQueue", t::XTaskQueueSetCurrentProcessTaskQueue as *const () as usize),
        ("XAsyncGetStatus", t::XAsyncGetStatus as *const () as usize),
        ("XAsyncGetResultSize", t::XAsyncGetResultSize as *const () as usize),
        ("XAsyncCancel", t::XAsyncCancel as *const () as usize),
        ("XAsyncRun", t::XAsyncRun as *const () as usize),
        ("XAsyncBegin", t::XAsyncBegin as *const () as usize),
        ("XAsyncSchedule", t::XAsyncSchedule as *const () as usize),
        ("XAsyncComplete", t::XAsyncComplete as *const () as usize),
        ("XAsyncGetResult", t::XAsyncGetResult as *const () as usize),
    ]
}
