//! The mip worker: a thread that builds a zoom level's tile pictures in small batches, so
//! the GTK thread only picks up finished results; and building the few that cannot wait.

use super::*;

/// Renderer-owned upload storage. Do not retain the document's Arc in a GBytes texture: doing so
/// makes every visible tile permanently shared and forces copy-on-write to clone the full tile
/// on the next brush edit. Upload bytes are prepared off the GTK thread and are disposable.
pub(super) struct OwnedTilePixels(pub(super) Vec<u32>);

impl AsRef<[u8]> for OwnedTilePixels {
    fn as_ref(&self) -> &[u8] {
        doc::as_bytes(self.0.as_slice())
    }
}

/// One tile to turn into upload pixels. Holds the document's pixel Arcs (the tile and its
/// neighbours, whose pixels make the picture's border) only until it is built.
pub(super) struct Job {
    pub(super) epoch: u64,
    pub(super) key: TileKey,
    pub(super) revision: u64,
    pub(super) serial: u64,
    pub(super) damage: IRect,
    /// The document's damage was consumed for this job: the tile was edited (see `make_job`).
    pub(super) edited: bool,
    pub(super) pixels: JobPixels,
    pub(super) tx: i32,
    pub(super) ty: i32,
    pub(super) tw: i32,
    pub(super) th: i32,
    pub(super) cw: i32,
    pub(super) ch: i32,
}

/// What a job's picture is made of: one layer's tile and its neighbours, or every visible
/// layer's (bottom to top, with its opacity) for a projection tile.
pub(super) enum JobPixels {
    Layer(doc::TileWindow),
    Stack(Vec<(f64, doc::TileWindow)>),
}

impl Job {
    /// The layer's tile window (None for a projection job).
    pub(super) fn window(&self) -> Option<&doc::TileWindow> {
        match &self.pixels {
            JobPixels::Layer(window) => Some(window),
            JobPixels::Stack(_) => None,
        }
    }

    pub(super) fn on_border(&self) -> bool {
        self.tx == 0 || self.ty == 0 || self.tx == self.tw - 1 || self.ty == self.th - 1
    }

    /// The tile's full-resolution picture (BUF x BUF): the tile, the border its neighbours
    /// show, and on the canvas edge the edge pixels repeated outward.
    pub(super) fn picture(&self) -> Vec<u32> {
        let mut pixels = match &self.pixels {
            JobPixels::Layer(window) => window.to_vec(),
            JobPixels::Stack(layers) => merged_picture(layers),
        };
        if self.on_border() {
            clamp_outside(&mut pixels, self.tx, self.ty, self.tw, self.th, self.cw, self.ch);
        }
        pixels
    }
}

pub(super) struct Finished {
    pub(super) epoch: u64,
    pub(super) key: TileKey,
    pub(super) revision: u64,
    pub(super) serial: u64,
    pub(super) damage: IRect,
    pub(super) pixels: Vec<u32>,
}

pub(super) struct WorkerShared {
    pub(super) queue: Mutex<VecDeque<Job>>,
    pub(super) wake: Condvar,
    pub(super) closed: AtomicBool,
}

#[derive(Default)]
pub(super) struct MipWorker {
    pub(super) shared: Option<Arc<WorkerShared>>,
    pub(super) results: Option<mpsc::Receiver<Finished>>,
    /// The thread could not be started or died: everything is then built on the spot, as before.
    pub(super) failed: bool,
}

impl MipWorker {
    /// The worker's queue, starting the thread on first use. None if there is no worker.
    pub(super) fn shared(&mut self) -> Option<Arc<WorkerShared>> {
        if self.shared.is_none() && !self.failed {
            let shared = Arc::new(WorkerShared {
                queue: Mutex::new(VecDeque::new()),
                wake: Condvar::new(),
                closed: AtomicBool::new(false),
            });
            let (sender, receiver) = mpsc::channel();
            let for_thread = shared.clone();
            match std::thread::Builder::new()
                .name("inku-mip".into())
                .spawn(move || worker_loop(for_thread, sender))
            {
                Ok(_) => {
                    self.shared = Some(shared);
                    self.results = Some(receiver);
                }
                Err(_) => self.failed = true,
            }
        }
        self.shared.clone()
    }
}

impl Drop for MipWorker {
    fn drop(&mut self) {
        if let Some(shared) = &self.shared {
            shared.closed.store(true, Ordering::Release);
            shared.wake.notify_all();
        }
    }
}

pub(super) fn worker_loop(shared: Arc<WorkerShared>, results: mpsc::Sender<Finished>) {
    loop {
        let batch: Vec<Job> = {
            let mut queue = shared.queue.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if shared.closed.load(Ordering::Acquire) {
                    return;
                }
                if !queue.is_empty() {
                    break;
                }
                queue = shared.wake.wait(queue).unwrap_or_else(|e| e.into_inner());
            }
            let Some(first) = queue.pop_front() else { continue };
            let (factor, smooth, gpu) = (first.key.mip_factor, first.key.smooth, first.key.gpu_mips);
            let mut batch = vec![first];
            while batch.len() < WORKER_BATCH {
                let same = queue.front().is_some_and(|job| {
                    job.key.mip_factor == factor && job.key.smooth == smooth && job.key.gpu_mips == gpu
                });
                if !same {
                    break;
                }
                if let Some(job) = queue.pop_front() {
                    batch.push(job);
                }
            }
            batch
        };
        let outputs = build_tiles(&batch);
        for (job, pixels) in batch.iter().zip(outputs) {
            let done = Finished {
                epoch: job.epoch,
                key: job.key,
                revision: job.revision,
                serial: job.serial,
                damage: job.damage,
                pixels,
            };
            if results.send(done).is_err() {
                return;
            }
        }
    }
}

/// Upload pixels for a batch of jobs that share one mip factor and filter. The GPU path hands
/// each tile's picture to the device; the CPU path runs the same kernel on all cores.
pub(super) fn build_tiles(jobs: &[Job]) -> Vec<Vec<u32>> {
    let started = std::time::Instant::now();
    let (tiles, on_gpu) = build_tiles_inner(jobs);
    // (Full-resolution jobs are plain copies: only real reductions count as "mip" work.)
    if jobs.first().is_some_and(|job| job.key.mip_factor > 1) {
        inku_diag::perf::mip_batch(tiles.len() as u64, started.elapsed().as_micros() as u64, on_gpu);
    }
    tiles
}

/// The pictures of the jobs that need one built here: canvas-edge tiles (their outside repeats the
/// edge pixels) and merged ones. Interior tiles' go together straight in the GPU's upload memory.
pub(super) fn edge_pictures(jobs: &[Job]) -> Vec<Option<Vec<u32>>> {
    jobs.iter().map(|job| (job.on_border() || job.window().is_none()).then(|| job.picture())).collect()
}

/// What the GPU reduces for each job: its `edge_pictures` picture, else its window.
pub(super) fn tile_sources<'a>(jobs: &'a [Job], edges: &'a [Option<Vec<u32>>]) -> Vec<inku_mip::TileSource<'a>> {
    jobs.iter()
        .zip(edges)
        .map(|(job, edge)| match (edge, job.window()) {
            (Some(p), _) => inku_mip::TileSource::Pixels(p),
            (None, Some(window)) => inku_mip::TileSource::Window(window),
            (None, None) => unreachable!("a job without a window has its picture built"),
        })
        .collect()
}

/// The reduced tiles, and whether the GPU produced them (false = CPU kernel, either because the
/// GPU path is off for this view or because it declined/failed this batch).
pub(super) fn build_tiles_inner(jobs: &[Job]) -> (Vec<Vec<u32>>, bool) {
    let Some(first) = jobs.first() else { return (Vec::new(), false) };
    let factor = first.key.mip_factor.max(1) as usize;
    let smooth = first.key.smooth;
    if smooth && first.key.gpu_mips && factor > 1 {
        let edges = edge_pictures(jobs);
        let inputs = tile_sources(jobs, &edges);
        if let Some(outputs) = inku_mip::lanczos3_downsample_tiles(&inputs, factor as u32)
            && outputs.len() == jobs.len() {
                return (outputs, true);
            }
        // The GPU declined or failed this batch (readback error, device busy / lost): CPU kernel.
        if inku_diag::log::enabled() {
            inku_diag::log::note(format!("GPU mip batch fell back to the CPU kernel (1/{factor} scale, {} tiles)", jobs.len()));
        }
    }
    let outputs = par_map(jobs, |job| prepare_tile_pixels(job.picture(), factor, smooth));
    (outputs, false)
}

impl TileTextureCache {
    /// Move finished worker output into `prepared`.
    pub(super) fn drain_finished(&mut self) {
        let mut received_required = false;
        let mut received_standin = false;
        let mut standins_done: Vec<Finished> = Vec::new();
        let mut dead = false;
        if let Some(results) = self.worker.results.as_ref() {
            loop {
                match results.try_recv() {
                    Ok(done) => {
                        if done.epoch != self.epoch {
                            continue;
                        }
                        if self.inflight.get(&done.key) == Some(&done.revision) {
                            self.inflight.remove(&done.key);
                        }
                        if self.required_keys.remove(&done.key) {
                            received_required = true;
                        }
                        let built = self.textures.get(&done.key).is_some_and(|entry| entry.revision == done.revision);
                        if built {
                            continue;
                        }
                        if done.key.mip_factor == STANDIN_FACTOR {
                            // Tiny: turned into a texture right after this loop, so it can
                            // stand in at once.
                            standins_done.push(done);
                            continue;
                        }
                        let bytes = glib::Bytes::from_owned(OwnedTilePixels(done.pixels));
                        self.prepared_inserts = self.prepared_inserts.wrapping_add(1);
                        self.prepared.insert(
                            done.key,
                            PreparedTile { revision: done.revision, serial: done.serial, damage: done.damage, used: self.tick, bytes },
                        );
                    }
                    Err(mpsc::TryRecvError::Empty) => break,
                    Err(mpsc::TryRecvError::Disconnected) => {
                        dead = true;
                        break;
                    }
                }
            }
        }
        for done in standins_done {
            let Some(texture) = self.standin_texture(done.pixels) else { continue };
            self.textures.insert(done.key, CachedTexture { revision: done.revision, serial: done.serial, used: self.tick, texture });
            self.standins.insert(done.key);
            received_standin = true;
        }
        if dead {
            let mut worker = MipWorker::default();
            worker.failed = true;
            self.worker = worker;
            self.inflight.clear();
            self.required_keys.clear();
            self.standin_busy = false;
            self.signature = None;
        }
        if received_required || received_standin {
            // Look again: what arrived can be shown now, and anything that arrived stale
            // (its tile was edited meanwhile) has to be asked for again.
            self.signature = None;
        }
    }

    /// Is the tile's picture (this revision) already held at some other mip level?
    pub(super) fn has_fallback(&self, key: &TileKey, revision: u64) -> bool {
        (0..=MAX_MIP_EXP).any(|exp| {
            let factor = 1u8 << exp;
            if factor == key.mip_factor {
                return false;
            }
            let other = TileKey { mip_factor: factor, gpu_mips: self.gpu_flag(key.smooth, factor), ..*key };
            self.textures.get(&other).is_some_and(|entry| entry.revision == revision)
        })
    }

    /// A job for the tile. `take` consumes the document's damage for it (only for a refresh of a
    /// texture that already exists: it can then be patched instead of re-uploaded).
    pub(super) fn make_job(&mut self, stack: &mut LayerStack, want: &Want, take: bool) -> Option<Job> {
        if self.previews.contains_key(&want.key.layer_id) {
            return None; // (shown from its effect preview: the document's pixels are not it)
        }
        let data = if take {
            stack.take_tile_render_data(want.layer_index, want.tx, want.ty)?
        } else {
            stack.tile_render_data(want.layer_index, want.tx, want.ty)?
        };
        let serial = {
            let counter = self.take_serial.entry((want.key.layer_id, want.key.tile_index)).or_insert(0);
            if take {
                *counter += 1;
            }
            *counter
        };
        Some(Job {
            epoch: self.epoch,
            key: want.key,
            revision: data.revision,
            serial,
            damage: if take { data.damage } else { IRect::EMPTY },
            edited: take,
            pixels: JobPixels::Layer(data.pixels),
            tx: want.tx,
            ty: want.ty,
            tw: data.tile_grid.0,
            th: data.tile_grid.1,
            cw: data.canvas_size.0,
            ch: data.canvas_size.1,
        })
    }

    /// Build jobs right now, on this thread (edited tiles, cold tiles, or no worker).
    pub(super) fn build_sync(&mut self, jobs: Vec<Job>) {
        let jobs = self.build_sync_on_gpu(jobs);
        if jobs.is_empty() {
            return;
        }
        let outputs = build_tiles(&jobs);
        for (job, pixels) in jobs.iter().zip(outputs) {
            let bytes = glib::Bytes::from_owned(OwnedTilePixels(pixels));
            self.prepared_inserts = self.prepared_inserts.wrapping_add(1);
            self.prepared.insert(
                job.key,
                PreparedTile { revision: job.revision, serial: job.serial, damage: job.damage, used: self.tick, bytes },
            );
        }
    }

    /// Replace the worker's queue: keep the jobs still wanted (urgent ones first), drop the rest,
    /// add the new ones.
    pub(super) fn submit(&mut self, shared: &WorkerShared, urgent: Vec<Job>, mut background: Vec<Job>, wanted: &HashMap<TileKey, u64>) {
        let mut queue = shared.queue.lock().unwrap_or_else(|e| e.into_inner());
        let mut kept_urgent = Vec::new();
        let mut kept_background = Vec::new();
        for job in queue.drain(..) {
            if wanted.get(&job.key) == Some(&job.revision) {
                if self.required_keys.contains(&job.key) {
                    kept_urgent.push(job);
                } else {
                    kept_background.push(job);
                }
            } else if self.inflight.get(&job.key) == Some(&job.revision) {
                self.inflight.remove(&job.key);
            }
        }
        let room = MAX_QUEUED_JOBS.saturating_sub(kept_urgent.len() + urgent.len() + kept_background.len());
        background.truncate(room);
        for job in urgent.iter().chain(background.iter()) {
            self.inflight.insert(job.key, job.revision);
        }
        queue.extend(kept_urgent);
        queue.extend(urgent);
        queue.extend(kept_background);
        queue.extend(background);
        drop(queue);
        shared.wake.notify_one();
    }
}
