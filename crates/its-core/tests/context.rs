use its_core::RunContext;
use std::time::Instant;

#[test]
fn cloned_handles_share_the_limit_until_the_last_owner_releases_its_permit() {
    let ctx = RunContext::new(8, None);
    let producer = ctx.clone();
    let page = producer.reserve(6).unwrap();
    assert_eq!(ctx.reserve(3).unwrap_err().code, "resource_exhausted");
    assert_eq!(
        ctx.reserve(usize::MAX).unwrap_err().code,
        "resource_exhausted"
    );
    let tail = ctx.reserve(2).unwrap();
    assert_eq!(ctx.used_bytes(), 8);
    drop(page);
    assert_eq!(ctx.used_bytes(), 2);
    drop(tail);
    assert_eq!(ctx.used_bytes(), 0);
    assert_eq!(ctx.peak_bytes(), 8);
}

#[test]
fn cancellation_prevents_new_work_without_freeing_a_page_in_use() {
    let ctx = RunContext::new(64, None);
    let page = ctx.reserve(32).unwrap();
    ctx.clone().cancel();
    assert_eq!(ctx.check().unwrap_err().code, "cancelled");
    assert_eq!(ctx.reserve(1).unwrap_err().code, "cancelled");
    assert_eq!(ctx.used_bytes(), 32);
    drop(page);
    assert_eq!(ctx.used_bytes(), 0);
    let expired = RunContext::new(64, Some(Instant::now()));
    assert_eq!(expired.reserve(1).unwrap_err().code, "deadline_exceeded");
}
