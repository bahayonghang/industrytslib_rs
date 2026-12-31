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
fn transferring_storage_reserves_only_the_difference_on_its_original_request() {
    let ctx = RunContext::new(12, None);
    let other = RunContext::new(12, None);
    let mut page = ctx.reserve(5).unwrap();
    page.merge(ctx.reserve(3).unwrap()).unwrap();
    assert_eq!(
        page.merge(other.reserve(1).unwrap()).unwrap_err().code,
        "invalid_config"
    );
    assert_eq!((ctx.used_bytes(), other.used_bytes()), (8, 0));
    assert_eq!(page.bytes(), 8);
    assert_eq!(page.bytes_in(&ctx.clone()), 8);
    assert_eq!(page.bytes_in(&other), 0);
    let page = ctx.resize(page, 12).unwrap();
    assert_eq!(ctx.peak_bytes(), 12);
    let page = ctx.clone().resize(page, 3).unwrap();
    let held = ctx.reserve(9).unwrap();
    assert_eq!(ctx.resize(page, 4).unwrap_err().code, "resource_exhausted");
    assert_eq!(ctx.used_bytes(), 9);
    assert_eq!(other.resize(held, 1).unwrap_err().code, "invalid_config");
    assert_eq!((ctx.used_bytes(), other.used_bytes()), (0, 0));
    let page = ctx.reserve(1).unwrap();
    ctx.cancel();
    assert_eq!(ctx.resize(page, 1).unwrap_err().code, "cancelled");
    assert_eq!(ctx.used_bytes(), 0);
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
    expired.clone().cancel();
    assert_eq!(expired.check().unwrap_err().code, "deadline_exceeded");
    assert_eq!(expired.reserve(0).unwrap_err().code, "deadline_exceeded");
}
