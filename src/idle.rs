use std::{
    pin::Pin,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    task::{Context, Poll},
    time::{Duration, Instant},
};

use axum::{
    body::Body,
    extract::{Request, State},
    middleware::Next,
    response::Response,
};
use bytes::Bytes;
use tracing::{error, info};

#[derive(Clone)]
pub(crate) struct IdleTracker {
    inner: Arc<IdleInner>,
}

struct IdleInner {
    in_flight: AtomicUsize,
    last_activity: Mutex<Instant>,
}

impl IdleTracker {
    pub(crate) fn new() -> Self {
        Self {
            inner: Arc::new(IdleInner {
                in_flight: AtomicUsize::new(0),
                last_activity: Mutex::new(Instant::now()),
            }),
        }
    }

    fn begin(&self) -> IdleGuard {
        self.inner.in_flight.fetch_add(1, Ordering::SeqCst);
        IdleGuard {
            inner: Arc::clone(&self.inner),
        }
    }

    fn is_idle_for(&self, timeout: Duration) -> bool {
        let in_flight = self.inner.in_flight.load(Ordering::SeqCst);
        let idle_for = match self.inner.last_activity.lock() {
            Ok(last) => last.elapsed(),
            Err(error) => {
                error!(%error, "idle tracker mutex poisoned; treating as active");
                return false;
            }
        };
        should_stop(in_flight, idle_for, timeout)
    }
}

struct IdleGuard {
    inner: Arc<IdleInner>,
}

impl Drop for IdleGuard {
    fn drop(&mut self) {
        match self.inner.last_activity.lock() {
            Ok(mut last) => *last = Instant::now(),
            Err(error) => error!(%error, "idle tracker mutex poisoned on guard drop"),
        }
        self.inner.in_flight.fetch_sub(1, Ordering::SeqCst);
    }
}

fn should_stop(in_flight: usize, idle_for: Duration, timeout: Duration) -> bool {
    !timeout.is_zero() && in_flight == 0 && idle_for >= timeout
}

pin_project_lite::pin_project! {
    struct GuardedBody {
        #[pin]
        inner: Body,
        guard: Option<IdleGuard>,
    }
}

impl http_body::Body for GuardedBody {
    type Data = Bytes;
    type Error = axum::Error;

    fn poll_frame(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<http_body::Frame<Self::Data>, Self::Error>>> {
        let this = self.project();
        let poll = this.inner.poll_frame(cx);
        if let Poll::Ready(None) = poll {
            this.guard.take();
        }
        poll
    }

    fn is_end_stream(&self) -> bool {
        self.inner.is_end_stream()
    }

    fn size_hint(&self) -> http_body::SizeHint {
        self.inner.size_hint()
    }
}

// The guard rides the response body so streamed SSE responses count as
// in-flight until the last frame; dropping the connection drops the body
// and releases the guard the same way.
pub(crate) async fn track_idle(
    State(idle): State<IdleTracker>,
    request: Request,
    next: Next,
) -> Response {
    let guard = idle.begin();
    let response = next.run(request).await;
    let (parts, body) = response.into_parts();
    Response::from_parts(
        parts,
        Body::new(GuardedBody {
            inner: body,
            guard: Some(guard),
        }),
    )
}

pub(crate) async fn shutdown_signal(idle: IdleTracker, idle_timeout: Duration) {
    let idle_watch = async {
        if idle_timeout.is_zero() {
            std::future::pending::<()>().await;
        }
        let period = idle_timeout
            .min(Duration::from_secs(60))
            .max(Duration::from_secs(1));
        let mut interval = tokio::time::interval(period);
        loop {
            interval.tick().await;
            if idle.is_idle_for(idle_timeout) {
                info!("idle timeout reached; shutting down");
                return;
            }
        }
    };
    let ctrl_c = async {
        if let Err(error) = tokio::signal::ctrl_c().await {
            error!(%error, "could not listen for ctrl-c");
            std::future::pending::<()>().await;
        }
        info!("received ctrl-c; shutting down");
    };
    let sigterm = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut signal) => {
                signal.recv().await;
                info!("received SIGTERM; shutting down");
            }
            Err(error) => {
                error!(%error, "could not listen for SIGTERM");
                std::future::pending::<()>().await;
            }
        }
    };
    tokio::select! {
        () = idle_watch => {}
        () = ctrl_c => {}
        () = sigterm => {}
    }
}

#[cfg(test)]
mod tests {
    use axum::body::to_bytes;

    use super::*;

    #[test]
    fn idle_shutdown_decision() {
        let cases = [
            (0, 900, 900, true),
            (0, 899, 900, false),
            (1, 10_000, 900, false),
            (0, 10_000, 0, false),
        ];

        for (in_flight, idle_secs, timeout_secs, expected) in cases {
            assert_eq!(
                should_stop(
                    in_flight,
                    Duration::from_secs(idle_secs),
                    Duration::from_secs(timeout_secs),
                ),
                expected,
                "in_flight={in_flight} idle={idle_secs}s timeout={timeout_secs}s"
            );
        }
    }

    #[tokio::test]
    async fn idle_guard_released_only_after_body_completes() {
        let tracker = IdleTracker::new();
        let guard = tracker.begin();
        let body = Body::new(GuardedBody {
            inner: Body::from("x"),
            guard: Some(guard),
        });
        assert_eq!(tracker.inner.in_flight.load(Ordering::SeqCst), 1);

        let bytes = to_bytes(body, 16).await.unwrap();
        assert_eq!(&bytes[..], b"x");
        assert_eq!(tracker.inner.in_flight.load(Ordering::SeqCst), 0);
    }
}
