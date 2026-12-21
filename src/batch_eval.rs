use std::cell::Cell;
use std::collections::VecDeque;
use std::marker::PhantomData;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

#[cfg_attr(not(test), expect(dead_code))]
pub(crate) const DEFAULT_FLUSH_TIMEOUT: Duration = Duration::from_micros(500);

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct Stopped;

struct ReplySlot<Resp> {
    result: Mutex<Option<Result<Resp, Stopped>>>,
    cv: Condvar,
}

impl<Resp> ReplySlot<Resp> {
    fn new() -> Self {
        Self {
            result: Mutex::new(None),
            cv: Condvar::new(),
        }
    }

    fn deliver(&self, value: Result<Resp, Stopped>) {
        let mut guard = self.result.lock().unwrap_or_else(|e| e.into_inner());
        debug_assert!(guard.is_none(), "reply slot already populated");
        *guard = Some(value);
        drop(guard);
        self.cv.notify_one();
    }

    fn wait(&self) -> Result<Resp, Stopped> {
        let mut guard = self.result.lock().unwrap_or_else(|e| e.into_inner());
        while guard.is_none() {
            guard = self.cv.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
        guard.take().unwrap()
    }
}

struct PendingRequest<Req, Resp> {
    req: Req,
    reply: Arc<ReplySlot<Resp>>,
}

type PendingBatch<Req, Resp> = (usize, Vec<Req>, Vec<Arc<ReplySlot<Resp>>>);

struct QueueState<Req, Resp> {
    queues: Vec<VecDeque<PendingRequest<Req, Resp>>>,
    active_workers: usize,
    closed: bool,
    worker_panicked: bool,
    wake_requested: bool,
}

impl<Req, Resp> QueueState<Req, Resp> {
    fn total_pending(&self) -> usize {
        self.queues.iter().map(VecDeque::len).sum()
    }

    fn drain_up_to(&mut self, model_id: usize, limit: usize) -> PendingBatch<Req, Resp> {
        let queue = &mut self.queues[model_id];
        let count = queue.len().min(limit);
        let mut reqs = Vec::with_capacity(count);
        let mut replies = Vec::with_capacity(count);
        for _ in 0..count {
            let item = queue.pop_front().unwrap();
            reqs.push(item.req);
            replies.push(item.reply);
        }
        (model_id, reqs, replies)
    }

    fn drain_full_model_batch(
        &mut self,
        max_batch_size: usize,
        start_model: &mut usize,
    ) -> Option<PendingBatch<Req, Resp>> {
        let num_models = self.queues.len();
        for offset in 0..num_models {
            let model_id = (*start_model + offset) % num_models;
            if self.queues[model_id].len() >= max_batch_size {
                *start_model = (model_id + 1) % num_models;
                return Some(self.drain_up_to(model_id, max_batch_size));
            }
        }
        None
    }

    fn drain_all_non_empty(
        &mut self,
        max_batch_size: usize,
        out: &mut VecDeque<PendingBatch<Req, Resp>>,
    ) {
        for model_id in 0..self.queues.len() {
            if !self.queues[model_id].is_empty() {
                out.push_back(self.drain_up_to(model_id, max_batch_size));
            }
        }
    }

    fn drain_all_replies(&mut self) -> Vec<Arc<ReplySlot<Resp>>> {
        let mut replies = Vec::with_capacity(self.total_pending());
        for queue in &mut self.queues {
            for item in queue.drain(..) {
                replies.push(item.reply);
            }
        }
        replies
    }
}

pub(crate) struct BatchQueue<Req, Resp> {
    state: Mutex<QueueState<Req, Resp>>,
    server_cv: Condvar,
    max_batch_size: usize,
    flush_timeout: Duration,
}

impl<Req, Resp> BatchQueue<Req, Resp> {
    #[cfg_attr(not(test), expect(dead_code))]
    pub(crate) fn channel(
        num_models: usize,
        num_workers: usize,
        max_batch_size: usize,
        flush_timeout: Duration,
    ) -> (BatchServer<Req, Resp>, Vec<BatchWorker<Req, Resp>>) {
        assert!(num_models > 0, "num_models must be positive");
        assert!(num_workers > 0, "num_workers must be positive");
        assert!(max_batch_size > 0, "max_batch_size must be positive");

        let queue = Arc::new(Self {
            state: Mutex::new(QueueState {
                queues: (0..num_models).map(|_| VecDeque::new()).collect(),
                active_workers: num_workers,
                closed: false,
                worker_panicked: false,
                wake_requested: false,
            }),
            server_cv: Condvar::new(),
            max_batch_size,
            flush_timeout,
        });

        let server = BatchServer {
            queue: Arc::clone(&queue),
        };
        let workers = (0..num_workers)
            .map(|_| BatchWorker {
                queue: Arc::clone(&queue),
                reply: Arc::new(ReplySlot::new()),
                _not_sync: PhantomData,
            })
            .collect();
        (server, workers)
    }

    fn close(&self) {
        let pending_replies = {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            state.closed = true;
            state.drain_all_replies()
        };
        self.server_cv.notify_all();
        for reply in pending_replies {
            reply.deliver(Err(Stopped));
        }
    }

    fn notify_server(&self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.wake_requested = true;
        drop(state);
        self.server_cv.notify_one();
    }
}

struct BatchGuard<'a, Req, Resp> {
    queue: &'a BatchQueue<Req, Resp>,
    batches: VecDeque<PendingBatch<Req, Resp>>,
}

impl<Req, Resp> Drop for BatchGuard<'_, Req, Resp> {
    fn drop(&mut self) {
        for (_, _, replies) in self.batches.drain(..) {
            for reply in replies {
                reply.deliver(Err(Stopped));
            }
        }
        if std::thread::panicking() {
            self.queue.close();
        }
    }
}

#[cfg_attr(not(test), expect(dead_code))]
pub(crate) struct BatchServer<Req, Resp> {
    queue: Arc<BatchQueue<Req, Resp>>,
}

#[cfg_attr(not(test), expect(dead_code))]
impl<Req, Resp> BatchServer<Req, Resp> {
    pub(crate) fn close(&self) {
        self.queue.close();
    }

    pub(crate) fn worker_panicked(&self) -> bool {
        self.queue
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .worker_panicked
    }

    pub(crate) fn serve_all(&mut self, eval_batch: impl FnMut(usize, &[Req]) -> Vec<Resp>) {
        self.serve_until(|| false, eval_batch);
    }

    pub(crate) fn serve_until(
        &mut self,
        mut should_pause: impl FnMut() -> bool,
        mut eval_batch: impl FnMut(usize, &[Req]) -> Vec<Resp>,
    ) {
        let mut guard = BatchGuard {
            queue: &self.queue,
            batches: VecDeque::new(),
        };
        let mut next_model = 0usize;
        let mut deadline: Option<Instant> = None;

        loop {
            // Clear wake_requested before checking should_pause() without holding queue lock.
            {
                let mut state = self.queue.state.lock().unwrap_or_else(|e| e.into_inner());
                if state.closed {
                    return;
                }
                state.wake_requested = false;
            }

            if should_pause() {
                return;
            }

            let mut state = self.queue.state.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if state.closed {
                    return;
                }
                if state.wake_requested {
                    break;
                }

                // (a) Any model queue reached max_batch_size -> flush that model's batch.
                if let Some(batch) =
                    state.drain_full_model_batch(self.queue.max_batch_size, &mut next_model)
                {
                    deadline = None;
                    guard.batches.push_back(batch);
                    break;
                }

                // (b) All remaining active workers are waiting -> flush all non-empty model queues.
                let total_pending = state.total_pending();
                if total_pending > 0 && total_pending >= state.active_workers {
                    deadline = None;
                    state.drain_all_non_empty(self.queue.max_batch_size, &mut guard.batches);
                    break;
                }

                if state.active_workers == 0 {
                    return;
                }

                if total_pending == 0 {
                    deadline = None;
                    state = self
                        .queue
                        .server_cv
                        .wait(state)
                        .unwrap_or_else(|e| e.into_inner());
                    continue;
                }

                // (c) Partial batch pending -> wait until flush_timeout expires.
                let batch_deadline =
                    *deadline.get_or_insert_with(|| Instant::now() + self.queue.flush_timeout);
                let remaining = batch_deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    deadline = None;
                    state.drain_all_non_empty(self.queue.max_batch_size, &mut guard.batches);
                    break;
                }

                let (next_state, wait_res) = self
                    .queue
                    .server_cv
                    .wait_timeout(state, remaining)
                    .unwrap_or_else(|e| e.into_inner());
                state = next_state;
                if wait_res.timed_out() {
                    // Force timeout flush on next iteration after re-checking closed/wake/(a)/(b).
                    deadline = Some(Instant::now());
                }
            }
            drop(state);

            while let Some((model_id, reqs, _)) = guard.batches.front_mut() {
                let model_id = *model_id;
                let reqs = std::mem::take(reqs);
                let resps = eval_batch(model_id, &reqs);
                let expected = guard.batches.front().unwrap().2.len();
                assert_eq!(
                    resps.len(),
                    expected,
                    "eval_batch returned {} responses for {} requests (model_id={model_id})",
                    resps.len(),
                    expected
                );
                let (_, _, replies) = guard.batches.pop_front().unwrap();
                for (reply, resp) in replies.into_iter().zip(resps) {
                    reply.deliver(Ok(resp));
                }
            }
        }
    }
}

impl<Req, Resp> Drop for BatchServer<Req, Resp> {
    fn drop(&mut self) {
        self.queue.close();
    }
}

pub(crate) struct BatchWorker<Req, Resp> {
    queue: Arc<BatchQueue<Req, Resp>>,
    reply: Arc<ReplySlot<Resp>>,
    _not_sync: PhantomData<Cell<()>>,
}

impl<Req, Resp> BatchWorker<Req, Resp> {
    pub(crate) fn infer(&self, model_id: usize, req: Req) -> Result<Resp, Stopped> {
        let should_notify = {
            let mut state = self.queue.state.lock().unwrap_or_else(|e| e.into_inner());
            assert!(
                model_id < state.queues.len(),
                "invalid model_id {model_id} for {} models",
                state.queues.len()
            );
            if state.closed {
                return Err(Stopped);
            }
            state.queues[model_id].push_back(PendingRequest {
                req,
                reply: Arc::clone(&self.reply),
            });
            let total_pending = state.total_pending();
            total_pending == 1
                || state.queues[model_id].len() >= self.queue.max_batch_size
                || total_pending >= state.active_workers
        };
        if should_notify {
            self.queue.server_cv.notify_one();
        }
        self.reply.wait()
    }

    #[cfg_attr(not(test), expect(dead_code))]
    pub(crate) fn notify_server(&self) {
        self.queue.notify_server();
    }
}

impl<Req, Resp> Drop for BatchWorker<Req, Resp> {
    fn drop(&mut self) {
        let panicking = std::thread::panicking();
        let pending_replies = {
            let mut state = self.queue.state.lock().unwrap_or_else(|e| e.into_inner());
            debug_assert!(state.active_workers > 0);
            state.active_workers -= 1;
            if panicking {
                state.worker_panicked = true;
                state.closed = true;
                state.drain_all_replies()
            } else {
                Vec::new()
            }
        };
        if panicking {
            self.queue.server_cv.notify_all();
            for reply in pending_replies {
                reply.deliver(Err(Stopped));
            }
        } else {
            self.queue.server_cv.notify_one();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Barrier;

    const LONG_TIMEOUT: Duration = Duration::from_secs(5);

    fn wait_until_pending<Req, Resp>(queue: &BatchQueue<Req, Resp>, target: usize) {
        while queue.state.lock().unwrap().total_pending() < target {
            std::thread::yield_now();
        }
    }

    #[test]
    fn test_batch_worker_is_send_and_not_sync() {
        fn assert_send<T: Send>() {}
        assert_send::<BatchWorker<usize, usize>>();
        assert_send::<BatchServer<usize, usize>>();

        // Compile-time !Sync check via trait resolution ambiguity if BatchWorker implemented Sync.
        trait NotSync<Marker> {
            const CHECK: () = ();
        }
        impl<T: ?Sized> NotSync<()> for T {}
        struct IsSync;
        impl<T: Sync + ?Sized> NotSync<IsSync> for T {}
        let () = <BatchWorker<usize, usize> as NotSync<_>>::CHECK;
    }

    #[test]
    fn test_max_batch_size_flush() {
        let (mut server, mut workers) = BatchQueue::<usize, usize>::channel(2, 4, 2, LONG_TIMEOUT);
        let w0 = workers.remove(0);
        let w1 = workers.remove(0);
        let w2 = workers.remove(0);
        let w3 = workers.remove(0);

        let started = Instant::now();
        let mut recorded_batches = Vec::new();
        let release_idle = Barrier::new(3);

        std::thread::scope(|s| {
            let h0 = s.spawn(|| {
                let worker = w0;
                let res = worker.infer(0, 10);
                release_idle.wait();
                res
            });
            let h1 = s.spawn(|| {
                let worker = w1;
                let res = worker.infer(0, 20);
                release_idle.wait();
                res
            });
            let h2 = s.spawn(|| {
                let worker = w2;
                // Stay alive without submitting until the first max_batch_size flush completes.
                release_idle.wait();
                worker.infer(1, 30)
            });
            let h3 = s.spawn(|| {
                let worker = w3;
                worker.infer(1, 40)
            });

            server.serve_all(|model_id, reqs| {
                assert!(reqs.len() <= 2);
                recorded_batches.push((model_id, reqs.len()));
                reqs.iter().map(|x| x + model_id * 1000 + 1).collect()
            });

            assert_eq!(h0.join().unwrap(), Ok(11));
            assert_eq!(h1.join().unwrap(), Ok(21));
            assert_eq!(h2.join().unwrap(), Ok(1031));
            assert_eq!(h3.join().unwrap(), Ok(1041));
        });

        assert!(started.elapsed() < Duration::from_secs(2));
        assert!(!server.worker_panicked());
        assert!(recorded_batches.contains(&(0, 2)));
        assert_eq!(recorded_batches.iter().map(|(_, n)| *n).sum::<usize>(), 4);
    }

    #[test]
    fn test_all_workers_waiting_flush_single_and_two_models() {
        // 1-model: 3 workers < max_batch_size (8) flush immediately when all 3 submit.
        let (mut server, workers) = BatchQueue::<usize, usize>::channel(1, 3, 8, LONG_TIMEOUT);
        let started = Instant::now();
        let mut batch_sizes = Vec::new();
        let round_barrier = Barrier::new(3);

        std::thread::scope(|s| {
            let handles: Vec<_> = workers
                .into_iter()
                .enumerate()
                .map(|(id, worker)| {
                    let round_barrier = &round_barrier;
                    s.spawn(move || {
                        let mut out = Vec::new();
                        for round in 0..3 {
                            round_barrier.wait();
                            out.push(worker.infer(0, round * 10 + id).unwrap());
                        }
                        out
                    })
                })
                .collect();

            server.serve_all(|model_id, reqs| {
                assert_eq!(model_id, 0);
                batch_sizes.push(reqs.len());
                reqs.iter().map(|x| x * 2).collect()
            });

            for (id, handle) in handles.into_iter().enumerate() {
                assert_eq!(
                    handle.join().unwrap(),
                    vec![id * 2, (10 + id) * 2, (20 + id) * 2]
                );
            }
        });
        assert!(started.elapsed() < Duration::from_secs(2));
        assert_eq!(batch_sizes.iter().sum::<usize>(), 9);
        assert!(batch_sizes.contains(&3));

        // 2-model: 4 workers split 2/2 across models 0 and 1 (< max_batch_size 8) flush both.
        let (mut server, workers) = BatchQueue::<usize, usize>::channel(2, 4, 8, LONG_TIMEOUT);
        let started = Instant::now();
        let mut model_counts = [0usize; 2];
        let round_barrier = Barrier::new(4);

        std::thread::scope(|s| {
            let handles: Vec<_> = workers
                .into_iter()
                .enumerate()
                .map(|(id, worker)| {
                    let round_barrier = &round_barrier;
                    let model_id = id % 2;
                    s.spawn(move || {
                        let mut out = Vec::new();
                        for round in 0..3 {
                            round_barrier.wait();
                            out.push(worker.infer(model_id, round * 100 + id).unwrap());
                        }
                        out
                    })
                })
                .collect();

            server.serve_all(|model_id, reqs| {
                model_counts[model_id] += reqs.len();
                reqs.iter().map(|x| x + model_id * 1000).collect()
            });

            for (id, handle) in handles.into_iter().enumerate() {
                let offset = (id % 2) * 1000;
                assert_eq!(
                    handle.join().unwrap(),
                    vec![id + offset, 100 + id + offset, 200 + id + offset]
                );
            }
        });
        assert!(started.elapsed() < Duration::from_secs(2));
        assert_eq!(model_counts, [6, 6]);
    }

    #[test]
    fn test_timeout_flush() {
        let timeout = Duration::from_millis(20);
        let (mut server, mut workers) = BatchQueue::<usize, usize>::channel(1, 2, 8, timeout);
        let w0 = workers.remove(0);
        let w1 = workers.remove(0);
        let done = AtomicBool::new(false);
        let release_w1 = Barrier::new(2);
        let mut batch_sizes = Vec::new();

        std::thread::scope(|s| {
            let h0 = s.spawn(|| {
                let worker = w0;
                let res = worker.infer(0, 7);
                done.store(true, Ordering::Release);
                release_w1.wait();
                res
            });
            let h1 = s.spawn(|| {
                let worker = w1;
                // Keep worker 1 alive without submitting until worker 0's request flushes via timeout.
                release_w1.wait();
                assert!(done.load(Ordering::Acquire));
                drop(worker);
            });

            server.serve_all(|model_id, reqs| {
                assert_eq!(model_id, 0);
                batch_sizes.push(reqs.len());
                reqs.iter().map(|x| x + 1).collect()
            });

            assert_eq!(h0.join().unwrap(), Ok(8));
            h1.join().unwrap();
        });

        assert_eq!(batch_sizes, vec![1]);
    }

    #[test]
    fn test_worker_drop_triggers_flush() {
        let (mut server, mut workers) = BatchQueue::<usize, usize>::channel(1, 2, 8, LONG_TIMEOUT);
        let queue = Arc::clone(&server.queue);
        let w0 = workers.remove(0);
        let w1 = workers.remove(0);
        let started = Instant::now();

        std::thread::scope(|s| {
            let h0 = s.spawn(move || w0.infer(0, 42));
            let h1 = s.spawn(|| {
                let worker = w1;
                wait_until_pending(&queue, 1);
                drop(worker);
            });

            server.serve_all(|_, reqs| reqs.iter().map(|x| x * 3).collect());

            assert_eq!(h0.join().unwrap(), Ok(126));
            h1.join().unwrap();
        });

        assert!(started.elapsed() < Duration::from_secs(2));
        assert!(!server.worker_panicked());
    }

    #[test]
    fn test_server_drop_and_panic_wake_waiting_workers_with_stopped() {
        // Case 1: Dropping BatchServer without serving wakes all queued workers with Err(Stopped).
        let (server, mut workers) = BatchQueue::<usize, usize>::channel(1, 2, 8, LONG_TIMEOUT);
        let w0 = workers.remove(0);
        let w1 = workers.remove(0);

        std::thread::scope(|s| {
            let h0 = s.spawn(move || w0.infer(0, 1));
            let h1 = s.spawn(move || w1.infer(0, 2));

            wait_until_pending(&server.queue, 2);
            drop(server);

            assert_eq!(h0.join().unwrap(), Err(Stopped));
            assert_eq!(h1.join().unwrap(), Err(Stopped));
        });

        // Case 2: Explicit close() fails subsequent infer() immediately with Err(Stopped).
        let (server, mut workers) = BatchQueue::<usize, usize>::channel(1, 1, 8, LONG_TIMEOUT);
        let worker = workers.remove(0);
        server.close();
        assert_eq!(worker.infer(0, 5), Err(Stopped));

        // Case 3: Panic inside eval_batch fails in-flight requests and closes the queue without deadlock.
        let (mut server, mut workers) = BatchQueue::<usize, usize>::channel(1, 2, 1, LONG_TIMEOUT);
        let w0 = workers.remove(0);
        let w1 = workers.remove(0);

        std::thread::scope(|s| {
            let h0 = s.spawn(move || w0.infer(0, 10));
            let h1 = s.spawn(move || w1.infer(0, 20));

            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                server.serve_all(|_, _| panic!("simulated server eval panic"));
            }));
            assert!(res.is_err());

            assert_eq!(h0.join().unwrap(), Err(Stopped));
            assert_eq!(h1.join().unwrap(), Err(Stopped));
        });
    }

    #[test]
    fn test_worker_panic_propagation_wakes_server_and_peers() {
        let (mut server, mut workers) = BatchQueue::<usize, usize>::channel(1, 2, 8, LONG_TIMEOUT);
        let queue = Arc::clone(&server.queue);
        let w0 = workers.remove(0);
        let w1 = workers.remove(0);
        let started = Instant::now();

        std::thread::scope(|s| {
            let h0 = s.spawn(move || w0.infer(0, 99));
            let h1 = s.spawn(move || {
                let _worker = w1;
                wait_until_pending(&queue, 1);
                panic!("simulated worker panic");
            });

            server.serve_all(|_, reqs| reqs.to_vec());

            assert!(server.worker_panicked());
            assert_eq!(h0.join().unwrap(), Err(Stopped));
            assert!(h1.join().is_err());
        });

        assert!(started.elapsed() < Duration::from_secs(2));
    }

    #[test]
    fn test_notify_server_race_free_pause_and_resume() {
        let (mut server, mut workers) = BatchQueue::<usize, usize>::channel(1, 1, 8, LONG_TIMEOUT);
        let worker = workers.remove(0);
        let pause = AtomicBool::new(false);
        let resume_barrier = Barrier::new(2);
        let rounds = 32usize;
        let started = Instant::now();

        std::thread::scope(|s| {
            let handle = s.spawn(|| {
                for r in 0..rounds {
                    // Alternate between waking an idle server and waking after an eval.
                    if r % 2 == 0 {
                        assert_eq!(worker.infer(0, r), Ok(r + 1));
                    }
                    pause.store(true, Ordering::Release);
                    worker.notify_server();
                    resume_barrier.wait();
                }
                assert_eq!(worker.infer(0, 1000), Ok(1001));
                drop(worker);
            });

            for _ in 0..rounds {
                server.serve_until(
                    || pause.load(Ordering::Acquire),
                    |_, reqs| reqs.iter().map(|x| x + 1).collect(),
                );
                assert!(pause.swap(false, Ordering::AcqRel));
                resume_barrier.wait();
            }

            server.serve_all(|_, reqs| reqs.iter().map(|x| x + 1).collect());
            handle.join().unwrap();
        });

        assert!(started.elapsed() < Duration::from_secs(2));
        assert!(!server.worker_panicked());

        // Waking from wait_timeout with a peer's pending request pauses without dropping it,
        // and resuming serves the pending request cleanly.
        let (mut server, mut workers) = BatchQueue::<usize, usize>::channel(1, 2, 8, LONG_TIMEOUT);
        let queue = Arc::clone(&server.queue);
        let w0 = workers.remove(0);
        let w1 = workers.remove(0);
        let pause = AtomicBool::new(false);
        let started = Instant::now();

        std::thread::scope(|s| {
            let h1 = s.spawn(move || w1.infer(0, 777));
            let h0 = s.spawn(|| {
                let worker = w0;
                wait_until_pending(&queue, 1);
                pause.store(true, Ordering::Release);
                worker.notify_server();
                // Keep worker alive until the server actually paused, then exit to trigger flush on resume.
                while pause.load(Ordering::Acquire) {
                    std::thread::yield_now();
                }
            });

            server.serve_until(
                || pause.load(Ordering::Acquire),
                |_, reqs| reqs.iter().map(|x| x + 1).collect(),
            );
            assert!(pause.swap(false, Ordering::AcqRel));

            server.serve_all(|_, reqs| reqs.iter().map(|x| x + 1).collect());
            h0.join().unwrap();
            assert_eq!(h1.join().unwrap(), Ok(778));
        });

        assert!(started.elapsed() < Duration::from_secs(2));
        assert!(!server.worker_panicked());
    }
}
