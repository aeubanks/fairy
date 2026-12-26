use std::cell::Cell;
use std::collections::VecDeque;
use std::marker::PhantomData;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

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
    in_flight_workers: usize,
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

    fn drain_model_batch(
        &mut self,
        min_len: usize,
        max_batch_size: usize,
        start_model: &mut usize,
    ) -> Option<PendingBatch<Req, Resp>> {
        let num_models = self.queues.len();
        for offset in 0..num_models {
            let model_id = (*start_model + offset) % num_models;
            if self.queues[model_id].len() >= min_len {
                *start_model = (model_id + 1) % num_models;
                return Some(self.drain_up_to(model_id, max_batch_size));
            }
        }
        None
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
                in_flight_workers: 0,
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
    current_replies: Option<Vec<Arc<ReplySlot<Resp>>>>,
    next_replies: Option<Vec<Arc<ReplySlot<Resp>>>>,
}

impl<Req, Resp> Drop for BatchGuard<'_, Req, Resp> {
    fn drop(&mut self) {
        for slot in [&mut self.current_replies, &mut self.next_replies] {
            if let Some(replies) = slot.take() {
                for reply in replies {
                    reply.deliver(Err(Stopped));
                }
            }
        }
        if std::thread::panicking() {
            self.queue.close();
        }
    }
}

pub(crate) struct BatchServer<Req, Resp> {
    queue: Arc<BatchQueue<Req, Resp>>,
}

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

    #[cfg(test)]
    pub(crate) fn serve_all(&mut self, eval_batch: impl FnMut(usize, &[Req]) -> Vec<Resp>) {
        self.serve_until(|| false, eval_batch);
    }

    #[cfg(test)]
    pub(crate) fn serve_until(
        &mut self,
        should_pause: impl FnMut() -> bool,
        mut eval_batch: impl FnMut(usize, &[Req]) -> Vec<Resp>,
    ) {
        self.serve_until_pipelined(
            should_pause,
            |model_id, reqs| eval_batch(model_id, reqs),
            |resps| resps,
        );
    }

    pub(crate) fn serve_all_pipelined<InFlight>(
        &mut self,
        submit: impl FnMut(usize, &[Req]) -> InFlight,
        finish: impl FnMut(InFlight) -> Vec<Resp>,
    ) {
        self.serve_until_pipelined(|| false, submit, finish);
    }

    fn next_batch(
        &self,
        next_model: &mut usize,
        in_flight_workers: usize,
        should_pause: &mut impl FnMut() -> bool,
    ) -> Option<PendingBatch<Req, Resp>> {
        // Bound waiting by flush_timeout when a batch is already in flight so idle free
        // workers never delay finishing and waking the in-flight batch indefinitely.
        let mut deadline =
            (in_flight_workers > 0).then(|| Instant::now() + self.queue.flush_timeout);

        loop {
            // Clear wake_requested before checking should_pause() without holding queue lock.
            {
                let mut state = self.queue.state.lock().unwrap_or_else(|e| e.into_inner());
                if state.closed {
                    return None;
                }
                state.wake_requested = false;
            }

            if should_pause() {
                return None;
            }

            let mut state = self.queue.state.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if state.closed {
                    return None;
                }
                if state.wake_requested {
                    break;
                }

                // (a) Any model queue reached max_batch_size -> flush that model's batch.
                if let Some(batch) = state.drain_model_batch(
                    self.queue.max_batch_size,
                    self.queue.max_batch_size,
                    next_model,
                ) {
                    return Some(batch);
                }

                // Workers blocked in the in-flight batch cannot submit again until finish()
                // delivers their replies, so only the remaining live workers can form the next batch.
                debug_assert!(state.active_workers >= in_flight_workers);
                let free_workers = state.active_workers.saturating_sub(in_flight_workers);
                let total_pending = state.total_pending();

                // (b) All remaining free workers are waiting -> flush a non-empty model queue.
                if total_pending > 0 && total_pending >= free_workers {
                    return state.drain_model_batch(1, self.queue.max_batch_size, next_model);
                }

                if free_workers == 0 {
                    return None;
                }

                if total_pending == 0 && in_flight_workers == 0 {
                    deadline = None;
                    state = self
                        .queue
                        .server_cv
                        .wait(state)
                        .unwrap_or_else(|e| e.into_inner());
                    continue;
                }

                // (c) Partial batch pending (or collecting next batch while one is in flight) ->
                // wait until flush_timeout expires.
                let batch_deadline =
                    *deadline.get_or_insert_with(|| Instant::now() + self.queue.flush_timeout);
                let remaining = batch_deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    return state.drain_model_batch(1, self.queue.max_batch_size, next_model);
                }

                // Publish in_flight_workers only while parked so the final free worker's infer()
                // wakes this wait immediately when total_pending + in_flight_workers == active_workers.
                state.in_flight_workers = in_flight_workers;
                let (next_state, wait_res) = self
                    .queue
                    .server_cv
                    .wait_timeout(state, remaining)
                    .unwrap_or_else(|e| e.into_inner());
                state = next_state;
                state.in_flight_workers = 0;
                if wait_res.timed_out() {
                    // Force timeout flush on next iteration after re-checking closed/wake/(a)/(b).
                    deadline = Some(Instant::now());
                }
            }
        }
    }

    pub(crate) fn serve_until_pipelined<InFlight>(
        &mut self,
        mut should_pause: impl FnMut() -> bool,
        mut submit: impl FnMut(usize, &[Req]) -> InFlight,
        mut finish: impl FnMut(InFlight) -> Vec<Resp>,
    ) {
        let mut guard = BatchGuard {
            queue: &self.queue,
            current_replies: None,
            next_replies: None,
        };
        let mut next_model = 0usize;

        while let Some((mut cur_model_id, first_reqs, first_replies)) =
            self.next_batch(&mut next_model, 0, &mut should_pause)
        {
            let mut cur_workers = first_replies.len();
            guard.current_replies = Some(first_replies);
            let mut current = submit(cur_model_id, &first_reqs);
            drop(first_reqs);

            loop {
                // Submit the next batch before finishing the in-flight batch so host graph
                // enqueue overlaps GPU execution instead of serializing behind synchronization.
                let next = self
                    .next_batch(&mut next_model, cur_workers, &mut should_pause)
                    .map(|(next_model_id, next_reqs, next_replies)| {
                        let next_workers = next_replies.len();
                        guard.next_replies = Some(next_replies);
                        let next_in_flight = submit(next_model_id, &next_reqs);
                        drop(next_reqs);
                        (next_model_id, next_workers, next_in_flight)
                    });

                let resps = finish(current);
                assert_eq!(
                    resps.len(),
                    cur_workers,
                    "finish returned {} responses for {} requests (model_id={cur_model_id})",
                    resps.len(),
                    cur_workers
                );
                for (reply, resp) in guard.current_replies.take().unwrap().into_iter().zip(resps) {
                    reply.deliver(Ok(resp));
                }

                if let Some((next_model_id, next_workers, next_in_flight)) = next {
                    guard.current_replies = guard.next_replies.take();
                    cur_model_id = next_model_id;
                    cur_workers = next_workers;
                    current = next_in_flight;
                } else {
                    break;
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
                || total_pending.saturating_add(state.in_flight_workers) >= state.active_workers
        };
        if should_notify {
            self.queue.server_cv.notify_one();
        }
        self.reply.wait()
    }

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
    use std::sync::Barrier;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    const LONG_TIMEOUT: Duration = Duration::from_secs(5);

    fn wait_until_pending<Req, Resp>(queue: &BatchQueue<Req, Resp>, target: usize) {
        while queue.state.lock().unwrap().total_pending() < target {
            std::thread::yield_now();
        }
    }

    fn wait_until_in_flight<Req, Resp>(queue: &BatchQueue<Req, Resp>, target: usize) {
        while queue.state.lock().unwrap().in_flight_workers < target {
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
        let release_idle = Barrier::new(2);

        std::thread::scope(|s| {
            let h0 = s.spawn(move || w0.infer(0, 10));
            let h1 = s.spawn(move || w1.infer(0, 20));
            let h2 = s.spawn(|| {
                let worker = w2;
                // Stay alive without submitting until the first max_batch_size flush fires.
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
                if model_id == 0 && reqs.len() == 2 {
                    release_idle.wait();
                }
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
        let start_barrier = Barrier::new(4);

        std::thread::scope(|s| {
            let handles: Vec<_> = workers
                .into_iter()
                .enumerate()
                .map(|(id, worker)| {
                    let start_barrier = &start_barrier;
                    let model_id = id % 2;
                    s.spawn(move || {
                        let mut out = Vec::new();
                        start_barrier.wait();
                        for round in 0..3 {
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

    #[test]
    fn test_pipelined_overlap_ordering_and_pause() {
        // Part 1: submit(1) happens-before finish(0) happens-before wake(0) happens-before finish(1).
        let (mut server, mut workers) = BatchQueue::<usize, usize>::channel(1, 4, 2, LONG_TIMEOUT);
        let batch_1_workers = workers.split_off(2);
        let allow_batch_1 = Barrier::new(3);
        let batch_1_submitted = AtomicBool::new(false);
        let batch_0_finished = AtomicBool::new(false);
        let batch_0_woken = AtomicUsize::new(0);
        let started = Instant::now();
        let mut submit_calls = 0usize;
        let mut finish_calls = 0usize;

        std::thread::scope(|s| {
            let batch_0_handles: Vec<_> = workers
                .into_iter()
                .enumerate()
                .map(|(i, worker)| {
                    let batch_1_submitted = &batch_1_submitted;
                    let batch_0_finished = &batch_0_finished;
                    let batch_0_woken = &batch_0_woken;
                    s.spawn(move || {
                        let res = worker.infer(0, i);
                        assert!(
                            batch_1_submitted.load(Ordering::Acquire),
                            "batch 1 must be submitted before batch 0 wakes"
                        );
                        assert!(
                            batch_0_finished.load(Ordering::Acquire),
                            "finish(0) must complete before batch 0 wakes"
                        );
                        batch_0_woken.fetch_add(1, Ordering::AcqRel);
                        res
                    })
                })
                .collect();
            let batch_1_handles: Vec<_> = batch_1_workers
                .into_iter()
                .enumerate()
                .map(|(i, worker)| {
                    let allow_batch_1 = &allow_batch_1;
                    s.spawn(move || {
                        allow_batch_1.wait();
                        worker.infer(0, i + 2)
                    })
                })
                .collect();

            server.serve_all_pipelined(
                |model_id, reqs| {
                    assert_eq!(model_id, 0);
                    let batch_idx = submit_calls;
                    submit_calls += 1;
                    if batch_idx == 0 {
                        allow_batch_1.wait();
                    } else if batch_idx == 1 {
                        assert!(
                            !batch_0_finished.load(Ordering::Acquire),
                            "submit(1) must run before finish(0)"
                        );
                        batch_1_submitted.store(true, Ordering::Release);
                    }
                    (batch_idx, reqs.to_vec())
                },
                |(batch_idx, reqs)| {
                    finish_calls += 1;
                    if batch_idx == 0 {
                        assert!(
                            batch_1_submitted.load(Ordering::Acquire),
                            "submit(1) must happen before finish(0)"
                        );
                        batch_0_finished.store(true, Ordering::Release);
                    } else if batch_idx == 1 {
                        assert_eq!(
                            batch_0_woken.load(Ordering::Acquire),
                            2,
                            "batch 0 workers must wake before finish(1)"
                        );
                    }
                    reqs.into_iter().map(|x| x + 100).collect()
                },
            );

            for (i, h) in batch_0_handles
                .into_iter()
                .chain(batch_1_handles)
                .enumerate()
            {
                assert_eq!(h.join().unwrap(), Ok(100 + i));
            }
        });

        assert!(started.elapsed() < Duration::from_secs(2));
        assert_eq!(submit_calls, 2);
        assert_eq!(finish_calls, 2);
        assert!(!server.worker_panicked());

        // Part 2: pause + notify_server() wakes next_batch out of wait_timeout without launching
        // batch 1, delivers batch 0, and preserves batch 1 in the queue for resume.
        let (mut server, mut workers) = BatchQueue::<usize, usize>::channel(1, 4, 2, LONG_TIMEOUT);
        let queue = Arc::clone(&server.queue);
        let mut batch_1_workers = workers.split_off(2);
        let w2 = batch_1_workers.remove(0);
        let w3 = batch_1_workers.remove(0);
        let allow_batch_1 = Barrier::new(2);
        let pause = AtomicBool::new(false);
        let started = Instant::now();
        let mut submit_calls = 0usize;
        let mut finish_calls = 0usize;

        std::thread::scope(|s| {
            let batch_0_handles: Vec<_> = workers
                .into_iter()
                .enumerate()
                .map(|(i, worker)| s.spawn(move || worker.infer(0, 10 + i)))
                .collect();
            let h2 = s.spawn(|| {
                let worker = w2;
                wait_until_in_flight(&queue, 2);
                pause.store(true, Ordering::Release);
                worker.notify_server();
                allow_batch_1.wait();
                worker.infer(0, 12)
            });
            let h3 = s.spawn(|| {
                let worker = w3;
                allow_batch_1.wait();
                worker.infer(0, 13)
            });

            server.serve_until_pipelined(
                || pause.load(Ordering::Acquire),
                |_, reqs| {
                    submit_calls += 1;
                    reqs.to_vec()
                },
                |reqs| {
                    finish_calls += 1;
                    reqs.into_iter().map(|x| x + 100).collect()
                },
            );

            assert!(started.elapsed() < Duration::from_secs(2));
            assert_eq!(submit_calls, 1);
            assert_eq!(finish_calls, 1);
            for (i, h) in batch_0_handles.into_iter().enumerate() {
                assert_eq!(h.join().unwrap(), Ok(110 + i));
            }
            wait_until_pending(&queue, 2);
            assert_eq!(queue.state.lock().unwrap().total_pending(), 2);

            pause.store(false, Ordering::Release);
            server.serve_all_pipelined(
                |_, reqs| {
                    submit_calls += 1;
                    reqs.to_vec()
                },
                |reqs| {
                    finish_calls += 1;
                    reqs.into_iter().map(|x| x + 100).collect()
                },
            );

            assert_eq!(h2.join().unwrap(), Ok(112));
            assert_eq!(h3.join().unwrap(), Ok(113));
        });

        assert_eq!(submit_calls, 2);
        assert_eq!(finish_calls, 2);
        assert!(!server.worker_panicked());
    }

    #[test]
    fn test_pipelined_panic_safety() {
        // Case 1: Panic inside submit(1) while batch 0 is in current_replies,
        // batch 1 is in next_replies, and a 5th worker is queued.
        let (mut server, mut workers) = BatchQueue::<usize, usize>::channel(1, 5, 2, LONG_TIMEOUT);
        let queue = Arc::clone(&server.queue);
        let rest_workers = workers.split_off(2);
        let allow_rest = Barrier::new(4);

        std::thread::scope(|s| {
            let mut handles: Vec<_> = workers
                .into_iter()
                .enumerate()
                .map(|(i, worker)| s.spawn(move || worker.infer(0, i)))
                .collect();
            handles.extend(rest_workers.into_iter().enumerate().map(|(i, worker)| {
                let allow_rest = &allow_rest;
                s.spawn(move || {
                    allow_rest.wait();
                    worker.infer(0, i + 2)
                })
            }));

            let mut submit_calls = 0usize;
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                server.serve_all_pipelined(
                    |_, reqs| {
                        let batch_idx = submit_calls;
                        submit_calls += 1;
                        if batch_idx == 0 {
                            allow_rest.wait();
                            wait_until_pending(&queue, 3);
                            reqs.to_vec()
                        } else {
                            panic!("simulated submit(1) panic");
                        }
                    },
                    |reqs| reqs,
                );
            }));
            assert!(res.is_err());

            for handle in handles {
                assert_eq!(handle.join().unwrap(), Err(Stopped));
            }
        });

        // Case 2: Panic inside finish(0) after submit(1) has already launched wakes both
        // in-flight batches and queued workers with Err(Stopped).
        let (mut server, mut workers) = BatchQueue::<usize, usize>::channel(1, 5, 2, LONG_TIMEOUT);
        let queue = Arc::clone(&server.queue);
        let rest_workers = workers.split_off(2);
        let allow_rest = Barrier::new(4);

        std::thread::scope(|s| {
            let mut handles: Vec<_> = workers
                .into_iter()
                .enumerate()
                .map(|(i, worker)| s.spawn(move || worker.infer(0, i)))
                .collect();
            handles.extend(rest_workers.into_iter().enumerate().map(|(i, worker)| {
                let allow_rest = &allow_rest;
                s.spawn(move || {
                    allow_rest.wait();
                    worker.infer(0, i + 2)
                })
            }));

            let mut submit_calls = 0usize;
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                server.serve_all_pipelined(
                    |_, reqs| {
                        let batch_idx = submit_calls;
                        submit_calls += 1;
                        if batch_idx == 0 {
                            allow_rest.wait();
                            wait_until_pending(&queue, 3);
                        }
                        reqs.to_vec()
                    },
                    |_reqs| -> Vec<usize> {
                        panic!("simulated finish(0) panic");
                    },
                );
            }));
            assert!(res.is_err());
            assert_eq!(submit_calls, 2);

            for handle in handles {
                assert_eq!(handle.join().unwrap(), Err(Stopped));
            }
        });
    }

    #[test]
    fn test_pipelined_free_worker_bounds() {
        // w <= b: zero free workers left while batch is in flight -> immediate finish without stall.
        for (num_workers, max_batch_size) in [(1usize, 1usize), (2, 2)] {
            let (mut server, workers) =
                BatchQueue::<usize, usize>::channel(1, num_workers, max_batch_size, LONG_TIMEOUT);
            let started = Instant::now();
            std::thread::scope(|s| {
                let handles: Vec<_> = workers
                    .into_iter()
                    .enumerate()
                    .map(|(i, worker)| {
                        s.spawn(move || {
                            let a = worker.infer(0, i).unwrap();
                            let b = worker.infer(0, i + 10).unwrap();
                            (a, b)
                        })
                    })
                    .collect();

                server.serve_all_pipelined(
                    |_, reqs| reqs.to_vec(),
                    |reqs| reqs.into_iter().map(|x| x * 2).collect(),
                );

                for (i, h) in handles.into_iter().enumerate() {
                    assert_eq!(h.join().unwrap(), (i * 2, (i + 10) * 2));
                }
            });
            assert!(started.elapsed() < Duration::from_secs(2));
        }

        // b < w < 2*b with free_workers >= 2: the second free worker wakes parked next_batch
        // solely via total_pending + in_flight_workers >= active_workers (total_pending == 2 < b),
        // submitting partial batch 1 strictly before finish(0) without waiting for LONG_TIMEOUT.
        let (mut server, mut workers) = BatchQueue::<usize, usize>::channel(1, 5, 3, LONG_TIMEOUT);
        let queue = Arc::clone(&server.queue);
        let w4 = workers.pop().unwrap();
        let w3 = workers.pop().unwrap();
        let batch_1_submitted = AtomicBool::new(false);
        let batch_0_finished = AtomicBool::new(false);
        let started = Instant::now();
        let mut submit_calls = 0usize;

        std::thread::scope(|s| {
            let h012: Vec<_> = workers
                .into_iter()
                .enumerate()
                .map(|(i, worker)| s.spawn(move || worker.infer(0, i + 1)))
                .collect();
            let h3 = s.spawn(|| {
                let worker = w3;
                wait_until_in_flight(&queue, 3);
                worker.infer(0, 98)
            });
            let h4 = s.spawn(|| {
                let worker = w4;
                while {
                    let s = queue.state.lock().unwrap();
                    s.in_flight_workers < 3 || s.total_pending() < 1
                } {
                    std::thread::yield_now();
                }
                worker.infer(0, 99)
            });

            server.serve_all_pipelined(
                |_, reqs| {
                    let idx = submit_calls;
                    submit_calls += 1;
                    if idx == 1 {
                        assert_eq!(reqs.len(), 2);
                        assert!(!batch_0_finished.load(Ordering::Acquire));
                        batch_1_submitted.store(true, Ordering::Release);
                    }
                    (idx, reqs.to_vec())
                },
                |(idx, reqs)| {
                    if idx == 0 {
                        assert!(batch_1_submitted.load(Ordering::Acquire));
                        batch_0_finished.store(true, Ordering::Release);
                    }
                    reqs.into_iter().map(|x| x + 10).collect()
                },
            );

            for (i, h) in h012.into_iter().enumerate() {
                assert_eq!(h.join().unwrap(), Ok(i + 11));
            }
            assert_eq!(h3.join().unwrap(), Ok(108));
            assert_eq!(h4.join().unwrap(), Ok(109));
        });

        assert!(started.elapsed() < Duration::from_secs(2));
        assert_eq!(submit_calls, 2);
    }

    #[test]
    fn test_pipelined_mid_flight_worker_drop_and_timeout() {
        // Case 1: Free worker drops while batch 0 is parked -> free_workers becomes 0 -> immediate finish.
        let (mut server, mut workers) = BatchQueue::<usize, usize>::channel(1, 3, 2, LONG_TIMEOUT);
        let queue = Arc::clone(&server.queue);
        let w2 = workers.pop().unwrap();
        let started = Instant::now();

        std::thread::scope(|s| {
            let h01: Vec<_> = workers
                .into_iter()
                .enumerate()
                .map(|(i, worker)| s.spawn(move || worker.infer(0, i + 1)))
                .collect();
            let h2 = s.spawn(|| {
                let worker = w2;
                wait_until_in_flight(&queue, 2);
                drop(worker);
            });

            server.serve_all_pipelined(
                |_, reqs| reqs.to_vec(),
                |reqs| reqs.into_iter().map(|x| x + 5).collect(),
            );

            for (i, h) in h01.into_iter().enumerate() {
                assert_eq!(h.join().unwrap(), Ok(i + 6));
            }
            h2.join().unwrap();
        });
        assert!(started.elapsed() < Duration::from_secs(2));

        // Case 2: Free worker drops leaving total_pending >= free_workers -> immediate submit(1) before finish(0).
        let (mut server, mut workers) = BatchQueue::<usize, usize>::channel(1, 4, 2, LONG_TIMEOUT);
        let queue = Arc::clone(&server.queue);
        let w3 = workers.pop().unwrap();
        let w2 = workers.pop().unwrap();
        let allow_rest = Barrier::new(3);
        let batch_1_submitted = AtomicBool::new(false);
        let started = Instant::now();
        let mut submit_calls = 0usize;

        std::thread::scope(|s| {
            let h01: Vec<_> = workers
                .into_iter()
                .enumerate()
                .map(|(i, worker)| s.spawn(move || worker.infer(0, i + 1)))
                .collect();
            let h2 = s.spawn(|| {
                let worker = w2;
                allow_rest.wait();
                worker.infer(0, 20)
            });
            let h3 = s.spawn(|| {
                let worker = w3;
                allow_rest.wait();
                while {
                    let s = queue.state.lock().unwrap();
                    s.in_flight_workers < 2 || s.total_pending() < 1
                } {
                    std::thread::yield_now();
                }
                drop(worker);
            });

            server.serve_all_pipelined(
                |_, reqs| {
                    let idx = submit_calls;
                    submit_calls += 1;
                    if idx == 0 {
                        allow_rest.wait();
                    } else if idx == 1 {
                        assert_eq!(reqs, &[20]);
                        batch_1_submitted.store(true, Ordering::Release);
                    }
                    (idx, reqs.to_vec())
                },
                |(idx, reqs)| {
                    if idx == 0 {
                        assert!(batch_1_submitted.load(Ordering::Acquire));
                    }
                    reqs.into_iter().map(|x| x + 1).collect()
                },
            );

            for (i, h) in h01.into_iter().enumerate() {
                assert_eq!(h.join().unwrap(), Ok(i + 2));
            }
            assert_eq!(h2.join().unwrap(), Ok(21));
            h3.join().unwrap();
        });
        assert!(started.elapsed() < Duration::from_secs(2));
        assert_eq!(submit_calls, 2);

        // Case 3: Stalled free workers are bounded by flush_timeout so batch 0 finishes without deadlock.
        let (mut server, mut workers) =
            BatchQueue::<usize, usize>::channel(1, 4, 2, Duration::from_millis(20));
        let stalled_workers = workers.split_off(2);
        let release_stalled = Barrier::new(4);
        let started = Instant::now();

        std::thread::scope(|s| {
            let h01: Vec<_> = workers
                .into_iter()
                .enumerate()
                .map(|(i, worker)| {
                    let release_stalled = &release_stalled;
                    s.spawn(move || {
                        let res = worker.infer(0, i + 1);
                        release_stalled.wait();
                        res
                    })
                })
                .collect();
            let h23: Vec<_> = stalled_workers
                .into_iter()
                .map(|worker| {
                    let release_stalled = &release_stalled;
                    s.spawn(move || {
                        release_stalled.wait();
                        drop(worker);
                    })
                })
                .collect();

            server.serve_all_pipelined(
                |_, reqs| reqs.to_vec(),
                |reqs| reqs.into_iter().map(|x| x * 3).collect(),
            );

            for (i, h) in h01.into_iter().enumerate() {
                assert_eq!(h.join().unwrap(), Ok((i + 1) * 3));
            }
            for h in h23 {
                h.join().unwrap();
            }
        });
        assert!(started.elapsed() < Duration::from_secs(2));
    }
}
