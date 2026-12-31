//! What the background does with a sound, without a window: pictures to look at, and a report in
//! numbers for whoever works on it (an agent, mostly): what was heard of what was played, how
//! soon, and what the picture did then. Only for tests.

use super::*;
use inku_audio::Sound;
use inku_audio::testing::{EVERY, Hit, PASSAGES, Tour, counted, judged};

fn collected(gpu: &mut Gpu) -> (u32, u32, Vec<u8>) {
    loop {
        if let Some(done) = gpu.collect().expect("no readback failure") {
            return done;
        }
        std::thread::yield_now();
    }
}

/// The shader text of a git revision.
fn shader_of(rev: &str) -> String {
    let file = |file: &&str| {
        let git = std::process::Command::new("git").args(["show", &format!("{rev}:./src/{file}")]).current_dir(env!("CARGO_MANIFEST_DIR")).output().expect("git");
        assert!(git.status.success(), "{}", String::from_utf8_lossy(&git.stderr));
        String::from_utf8(git.stdout).expect("text")
    };
    SHADER_FILES.iter().map(file).collect()
}

/// Two versions of the shader on the last picture: how far apart its colours are, and what each pass takes the GPU. Timed in
/// turns, and each time against the one just before: what else the GPU does then slows both.
fn compared(new: &mut Gpu, old: &mut Gpu, u: &Uniforms) -> String {
    let [a, b] = [&mut *new, &mut *old].map(|gpu| collected(gpu).2);
    let value = |b: &[u8; 2]| f16_to_f32(u16::from_le_bytes(*b)) * 255.0;
    let off: Vec<f32> = a.as_chunks::<2>().0.iter().zip(b.as_chunks::<2>().0).map(|(a, b)| (value(a) - value(b)).abs()).collect();
    let turns: Vec<_> = (0..120).map(|_| (new.passes_ms(u), old.passes_ms(u))).collect();
    let mut said = format!("colours differ by {:.2}/255 at most, {:.3} on average", off.iter().fold(0.0f32, |m, d| m.max(*d)), off.iter().sum::<f32>() / off.len() as f32);
    let row = |name: String, of: &dyn Fn(&[f64]) -> f64| {
        let now = middle(turns.iter().map(|(n, _)| of(n)).collect());
        let mut share: Vec<f64> = turns.iter().map(|(n, o)| of(n) / of(o).max(1e-9)).collect();
        share.sort_by(f64::total_cmp);
        format!("\n  {name}: {now:.3} ms, {:.2} of the old (half of them {:.2}..{:.2})", share[60], share[30], share[90])
    };
    said += &row("all passes".into(), &|p| p.iter().sum());
    if turns[0].0.len() == turns[0].1.len() {
        // (A pass that takes next to nothing says nothing.)
        (0..turns[0].0.len()).filter(|&i| turns[0].0[i] > 0.05).for_each(|i| said += &row(format!("pass {i}"), &|p| p[i]));
    }
    said
}

/// A picture in numbers.
struct Measured {
    at: f32,
    scene: String,
    loud: f32,
    /// 0..1: how light, how colourful, how much of it is as bright as a screen gets.
    light: f32,
    colour: f32,
    clipped: f32,
    /// How much it changed since the last one (a twentieth of a second).
    change: f32,
    /// How much detail there is, and of that how much is level lines and how much upright ones (0.5 each = neither).
    detail: f32,
    level: f32,
}

#[derive(Default)]
struct Seen {
    all: Vec<Measured>,
    last: Vec<[f32; 3]>,
}

const ACROSS: usize = 320;
const DOWN: usize = 200;

impl Seen {
    fn look(&mut self, at: f32, sound: &Sound, scene: &str, (w, h, px): &(u32, u32, Vec<u8>)) {
        let (w, h) = (*w as usize, *h as usize);
        let channel = |i: usize| f16_to_f32(u16::from_le_bytes([px[i], px[i + 1]])).clamp(0.0, 1.0);
        let small: Vec<[f32; 3]> = (0..ACROSS * DOWN)
            .map(|i| (i / ACROSS * h / DOWN * w + i % ACROSS * w / ACROSS) * 8)
            .map(|i| [channel(i), channel(i + 2), channel(i + 4)])
            .collect();
        let mean = |f: &dyn Fn(usize) -> f32| (0..small.len()).map(f).sum::<f32>() / small.len() as f32;
        let grey = |i: usize| 0.3 * small[i][0] + 0.6 * small[i][1] + 0.1 * small[i][2];
        let off = |step: usize| mean(&|i| (grey(i) - grey((i + step).min(small.len() - 1))).abs());
        let (across, down) = (off(1), off(ACROSS));
        let change = if self.last.is_empty() { 0.0 } else { mean(&|i| (0..3).map(|c| (small[i][c] - self.last[i][c]).abs()).sum::<f32>() / 3.0) };
        self.all.push(Measured {
            at,
            scene: scene.into(),
            loud: sound.fine.as_flattened().iter().sum::<f32>() / 48.0,
            light: mean(&grey),
            colour: mean(&|i| small[i].iter().fold(0.0f32, |a, &b| a.max(b)) - small[i].iter().fold(1.0f32, |a, &b| a.min(b))),
            clipped: mean(&|i| small[i].iter().any(|&c| c > 0.99) as u8 as f32),
            change,
            detail: across + down,
            level: down / (across + down).max(1e-6),
        });
        self.last = small;
    }

    /// A table: a line for each passage of the tour, or for every four seconds of another sound.
    fn tell(&self, tour: Option<&Tour>, heard: &[Sound]) {
        let long = heard.len() as f32 * EVERY as f32;
        let passages: Vec<(String, f32)> = match tour {
            Some(_) => PASSAGES.iter().map(|(name, at)| (name.to_string(), *at)).collect(),
            None => (0..=(long / 4.0) as usize).map(|i| (format!("{} s", i * 4), i as f32 * 4.0)).collect(),
        };
        let hits = counted(heard);
        println!("REPORT hits are heard/real; bpm = at its end; follows = how the picture's change goes with the loudness (-1..1); level = share of detail in horizontal lines (0.5 = neither way)");
        println!("REPORT {:30} {:>7} {:>7} {:>7} {:>7} | {:>4} {:>5} {:>5} {:>5} {:>5} {:>5} {:>5} {:>5} | {:>5} {:>6} {:>7} {:>6} {:>7} {:>6} {:>5} | scenes", "passage", "kick", "snare", "hat", "note", "bpm", "sure", "loud", "tail", "echo", "wide", "tens", "rough", "light", "colour", "clipped", "change", "follows", "detail", "level");
        for two in passages.windows(2) {
            let (name, from, to) = (&two[0].0, two[0].1, two[1].1);
            let within = |t: f32| (from..to).contains(&t);
            let count = |hit: Hit| {
                let heard = hits.iter().filter(|(t, h)| *h == hit && within(*t)).count();
                tour.map_or(format!("{heard}"), |tour| format!("{heard}/{}", tour.hits.iter().filter(|(t, h)| *h == hit && within(*t)).count()))
            };
            let sounds: Vec<&Sound> = heard.iter().enumerate().filter(|(i, _)| within(*i as f32 * EVERY as f32)).map(|(_, s)| s).collect();
            let of = |f: fn(&Sound) -> f32| sounds.iter().map(|s| f(s)).sum::<f32>() / sounds.len().max(1) as f32;
            let seen: Vec<&Measured> = self.all.iter().filter(|m| within(m.at)).collect();
            let mean = |f: fn(&Measured) -> f32| seen.iter().map(|m| f(m)).sum::<f32>() / seen.len().max(1) as f32;
            let mut scenes: Vec<&str> = seen.iter().map(|m| m.scene.as_str()).collect();
            scenes.dedup();
            println!("REPORT {name:30} {:>7} {:>7} {:>7} {:>7} | {:4.0} {:5.2} {:5.2} {:5.2} {:5.2} {:5.2} {:5.2} {:5.2} | {:5.2} {:6.2} {:7.3} {:6.3} {:7.2} {:6.3} {:5.2} | {}",
                count(Hit::Kick), count(Hit::Snare), count(Hit::Hat), count(Hit::Note), sounds.last().map_or(0.0, |s| 60.0 / s.period), of(|s| s.steady), of(|s| s.volume), of(|s| s.tail), of(|s| s.echo), of(|s| s.wide), of(|s| s.tension), of(|s| s.rough),
                mean(|m| m.light), mean(|m| m.colour), mean(|m| m.clipped), mean(|m| m.change), follows(&seen), mean(|m| m.detail), mean(|m| m.level), scenes.join(" > "));
        }
        for hit in [Hit::Kick, Hit::Snare, Hit::Hat, Hit::Note] {
            if let Some(tour) = tour {
                let (real, got, more, middle, slow) = judged(tour, &hits, hit);
                println!("REPORT {hit:?}: {got} of {real} heard, {more} for nothing, {middle:.0} ms late (the slowest tenth {slow:.0} ms); the picture shows it in its next frame");
            }
        }
    }
}

/// How the pictures' change goes with the loudness, -1..1.
fn follows(seen: &[&Measured]) -> f32 {
    let n = seen.len().max(1) as f32;
    let (a, b) = (seen.iter().map(|m| m.loud).sum::<f32>() / n, seen.iter().map(|m| m.change).sum::<f32>() / n);
    let sum = |f: &dyn Fn(&Measured) -> f32| seen.iter().map(|m| f(m)).sum::<f32>();
    let both = sum(&|m| (m.loud - a) * (m.change - b));
    both / (sum(&|m| (m.loud - a).powi(2)) * sum(&|m| (m.change - b).powi(2))).sqrt().max(1e-9)
}

/// The canvas in the middle of the window.
fn centred(size: (f32, f32), scale: f64, canvas: (f32, f32), zoom: f32) -> Placement {
    let to = |side: f32, long: f32| -(side - long * zoom) * 0.5 / zoom;
    Placement { size, scale, to_canvas: ([1.0 / zoom, 0.0, 0.0, 1.0 / zoom], [to(size.0, canvas.0), to(size.1, canvas.1)]), zoom, canvas, radius: 8.0, pointer: None, pressed: false, presses: 0 }
}

/// Not a test. `INKU_SOUND_SHOW="out.rgb in.f32 rrggbb,rrggbb 560x380 3.2,17.5 full"`, all but
/// the first optional:
/// * where the raw RGB frames go (640 x 400, half the window they stand for, 60 a second);
/// * the sound: stereo 48 kHz 32-bit floats, `-` = 12 s of the made-up beat, `tour` = a minute and a half
///   that tries out everything (`inku_audio::testing::tour`);
/// * the drawing's colours (upright bands) and its size;
/// * moments in seconds: only these are drawn, and what is heard then is printed. With `report`
///   after it (any moment will do) nothing is drawn: a table (REPORT) says what was heard and what
///   the picture did, passage by passage;
/// * `stir`: a pointer moves about at the left; `0`..: only that scene; `full`: at the window's own
///   size; `turned=degrees`: the view rolled; `zoom=0.3`: zoomed; `jump=0.2,6`: to that zoom at once, so many pictures before each moment; `scale=2`: a finer screen; `only=Sort` (any `turns::Extra`, or two: `Life+Letters`): that effect alone; `over=Rays` (any `over::Over`, or `Shock`): that over it all; `dots=1`: that dither (`print::Print::dots`); `rip=2,1.5`: that rip, so many seconds after it began; `press=seconds`: a press at the left, held for a second (with `spam`: many quick ones); `kind=Metal` (any `inku_audio::testing::Kind`, sound `-`): 60 s of that song; `cover=rrggbb,rrggbb`: the colours of the cover of what is playing (`coverfirst`: they lead); `tuned=file`: that tuning (the user's own: `~/.local/share/inku/music-background.conf`); `view=3`: one of `stage::VIEWS`; `filled`: a song that begins on a ground of strong colour; `cost`: what a picture takes the GPU, and listening the CPU;
///   `against=HEAD`: only compare the moments with the shaders of that revision, as `scripts/dev.sh shader` does.
#[test]
#[ignore = "writes a video"]
fn sound_show() {
    use std::io::Write;
    let how = std::env::var("INKU_SOUND_SHOW").expect("INKU_SOUND_SHOW=out.rgb");
    let mut how = how.split_whitespace();
    let out = how.next().expect("INKU_SOUND_SHOW=out.rgb");
    let began = std::time::Instant::now();
    let tour = (how.clone().next() == Some("tour")).then(inku_audio::testing::tour);
    let heard = match how.next().filter(|&path| path != "-") {
        Some("tour") => inku_audio::testing::heard(tour.as_ref().expect("asked for").frames.iter().copied()),
        Some(path) => {
            let bytes = std::fs::read(path).expect("the sound");
            let f = |b: &[u8]| f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            inku_audio::testing::heard(bytes.as_chunks::<8>().0.iter().map(|b| (f(&b[..4]), f(&b[4..]))))
        }
        None => match how.clone().find_map(|h| h.strip_prefix("kind=")) {
            Some(kind) => {
                let kind = inku_audio::testing::KINDS.into_iter().find(|k| format!("{k:?}") == kind).expect("a kind");
                inku_audio::testing::heard(inku_audio::testing::song(kind, 60.0))
            }
            None => inku_audio::testing::heard(inku_audio::testing::demo(12.0)),
        },
    };
    let listened = began.elapsed();
    let papers: Vec<[u8; 3]> = how
        .next()
        .unwrap_or("ffffff")
        .split(',')
        .map(|c| u32::from_str_radix(c, 16).expect("rrggbb"))
        .map(|c| [(c >> 16) as u8, (c >> 8) as u8, c as u8])
        .collect();
    let canvas = how.next().and_then(|s| s.split_once('x').map(|(w, h)| (w.parse().unwrap(), h.parse().unwrap()))).unwrap_or((560.0f32, 380.0f32));
    let report = how.clone().any(|h| h == "report");
    let stills: Option<Vec<usize>> = if report { how.next().map(|_| Vec::new()) } else { how.next().map(|s| s.split(',').map(|t| (t.parse::<f64>().expect("seconds") * 60.0) as usize).collect()) };
    let how: Vec<&str> = how.collect();
    if how.contains(&"cost") {
        println!("COST of listening: {:.2}% of a core", 100.0 * listened.as_secs_f64() / (heard.len() as f64 * inku_audio::testing::EVERY));
    }
    let (stir, full) = (how.contains(&"stir"), how.contains(&"full"));
    assert!(inku_gpu::wait_until_ready());
    let mut gpu = Gpu::new(inku_gpu::shared_context().expect("a GPU")).expect("pipeline builds");
    let mut old = how.iter().find_map(|h| h.strip_prefix("against=")).map(|rev| Gpu::of(inku_gpu::shared_context().expect("a GPU"), &shader_of(rev)).expect("the old shaders fit today's uniforms"));
    let mut anim = Backdrop::new().anim;
    if let Some(scene) = how.iter().find_map(|h| h.parse().ok()) {
        anim.pulse.hold_scene(scene);
    }
    if let Some(cover) = how.iter().find_map(|h| h.strip_prefix("cover=")) {
        let px: Vec<u8> = cover.split(',').map(|c| u32::from_str_radix(c, 16).expect("rrggbb")).flat_map(|c| [(c >> 16) as u8, (c >> 8) as u8, c as u8, 255].repeat(20)).collect();
        anim.cover = swatches(&px);
    }
    anim.pulse.named(how.contains(&"filled") as u64);
    anim.cover_first = how.contains(&"coverfirst");
    if let Some(file) = how.iter().find_map(|h| h.strip_prefix("tuned=")) {
        tune::set_all(&tune::from_text(&std::fs::read_to_string(file).expect("the tuning")).expect("a tuning"));
    }
    if let Some(view) = how.iter().find_map(|h| h.strip_prefix("view=")) {
        stage::look(view.parse().expect("which"));
    }
    let mut seen = Seen::default();
    let mut pressed_at = None;
    let paper_at = |x: usize| papers[x * papers.len() / SAMPLE];
    let px: Vec<u8> = (0..SAMPLE * SAMPLE).flat_map(|i| { let [r, g, b] = paper_at(i % SAMPLE); [r, g, b, 255] }).collect();
    anim.take_colours(&px);
    (anim.cur, anim.edge) = (anim.goal, anim.edge_goal);
    let size = (1280.0f32, 800.0f32);
    let scale: f64 = how.iter().find_map(|h| h.strip_prefix("scale=")).map_or(1.0, |s| s.parse().expect("a scale"));
    let zoom: f32 = how.iter().find_map(|h| h.strip_prefix("zoom=")).map_or(1.0, |z| z.parse().expect("a zoom"));
    let mut place = centred(size, scale, canvas, zoom);
    let jump = how.iter().find_map(|h| h.strip_prefix("jump=")?.split_once(',')).map(|(zoom, n)| (centred(size, scale, canvas, zoom.parse().expect("a zoom")), n.parse::<usize>().expect("frames")));
    if let Some(turned) = how.iter().find_map(|h| h.strip_prefix("turned=")) {
        // (The view rolled about the window's middle.)
        let (sin, cos) = turned.parse::<f32>().expect("degrees").to_radians().sin_cos();
        let (x, y) = (size.0 * 0.5, size.1 * 0.5);
        place.to_canvas = ([cos, -sin, sin, cos], [canvas.0 * 0.5 - cos * x - sin * y, canvas.1 * 0.5 + sin * x - cos * y]);
    }
    if let Some(press) = how.iter().find_map(|h| h.strip_prefix("press=")) {
        pressed_at = Some(press.parse::<f32>().expect("seconds"));
    }
    let mut file = std::io::BufWriter::new(std::fs::File::create(out).expect("the output"));
    for frame in 0..(heard.len() as f64 * inku_audio::testing::EVERY * 60.0) as usize {
        let now = (frame as f64 / 60.0 / inku_audio::testing::EVERY) as usize;
        if stills.is_some() && !report && frame % 120 == 0 {
            let s = &heard[now.min(heard.len() - 1)];
            println!("{:3} s: beats {} snaps {} ticks {} notes {} drops {} part {} chords {} | level {:.2} lift {:.2} volume {:.2} punch {:.2} tension {:.2} mode {:.2} wide {:.2} clear {:.2} swell {:.2} frenzy {:.2} rough {:.2} steady {:.2}",
                frame / 60, s.beats, s.snaps, s.ticks, s.notes, s.drops, s.part, s.chords, s.level, s.lift, s.volume, s.punch, s.tension, s.mode, s.wide, s.clear, s.swell, s.frenzy, s.rough, s.steady);
        }
        if let (Some((after, n)), Some(stills)) = (&jump, &stills) {
            let near = stills.iter().any(|&s| (frame..frame + n).contains(&s));
            (place.to_canvas, place.zoom) = if near { (after.to_canvas, after.zoom) } else { let was = centred(size, scale, canvas, zoom); (was.to_canvas, was.zoom) };
        }
        if stir {
            let t = frame as f32 / 60.0;
            place.pointer = Some((170.0 + 110.0 * (2.9 * t).sin(), 400.0 + 260.0 * (1.9 * t).cos()));
        }
        if let Some(at) = pressed_at {
            let t = frame as f32 / 60.0;
            if how.contains(&"spam") {
                // (Seven a second for two seconds.)
                let n = ((t - at) * 7.0).clamp(0.0, 14.0);
                (place.pointer, place.pressed, place.presses) = (Some((200.0, 420.0)), n < 14.0 && n.fract() > 0.0 && n.fract() < 0.5, n.ceil() as u32);
            } else {
                (place.pointer, place.pressed, place.presses) = (Some((200.0, 420.0)), (at..at + 1.0).contains(&t), (t >= at) as u32);
            }
        }
        if let Some(only) = how.iter().find_map(|h| h.strip_prefix("only=")) {
            anim.pulse.hold_extra(only);
        }
        if let Some(over) = how.iter().find_map(|h| h.strip_prefix("over=")) {
            anim.pulse.hold_over(over);
        }
        if let Some((rip, age)) = how.iter().find_map(|h| h.strip_prefix("rip=")?.split_once(',')) {
            anim.pulse.hold_rip(rip.parse().expect("which"), age.parse().expect("seconds"));
        }
        if let Some(kind) = how.iter().find_map(|h| h.strip_prefix("dots=")) {
            anim.pulse.hold_dots(kind.parse().expect("0..3"));
        }
        let look = anim.advance((1.0 / 60.0, 1.0 / 60.0), &place, false, &heard[now.min(heard.len() - 1)], false);
        if stills.is_some() && !report && frame % 60 == 0 {
            println!("SCENES {:3} s {}", frame / 60, anim.pulse.scenes_shown());
        }
        if report {
            if frame % 3 == 0 {
                gpu.submit(look.w, look.h, &look.u, false);
                seen.look(frame as f32 / 60.0, &heard[now.min(heard.len() - 1)], &anim.pulse.leading(), &collected(&mut gpu));
            }
            continue;
        }
        if let Some(stills) = &stills {
            if !stills.contains(&frame) {
                // (The seconds before are drawn too: trails are left by them, and the fluid is what they made it.)
                if stills.iter().any(|&s| (frame..frame + 480).contains(&s)) {
                    for gpu in [Some(&mut gpu), old.as_mut()].into_iter().flatten() {
                        gpu.submit(look.w, look.h, &look.u, false);
                        collected(gpu);
                    }
                }
                continue;
            }
            println!("{:.1} s: {:?}", frame as f64 / 60.0, heard[now.min(heard.len() - 1)]);
        }
        gpu.submit(look.w, look.h, &look.u, false);
        if let Some(old) = &mut old {
            old.submit(look.w, look.h, &look.u, false);
            println!("AGAINST at {:.1} s, {}x{}, scenes {}: {}", frame as f64 / 60.0, look.w, look.h, anim.pulse.scenes_shown().split(" |").next().unwrap_or_default().trim(), compared(&mut gpu, old, &look.u));
            continue;
        }
        if how.contains(&"cost") {
            println!("COST at {}x{}: {:.3} ms of GPU a picture", look.w, look.h, gpu.cost_ms(&look.u));
            println!("COST by pass: {}", gpu.costs_ms(&look.u).iter().map(|ms| format!("{ms:.3}")).collect::<Vec<_>>().join(" "));
        }
        let (w, h, px) = collected(&mut gpu);
        // (Every frame the same size, whatever was drawn; `full`: a still as it is on the screen.)
        let (wide, high) = if full { (1280, 800) } else { (640, 400) };
        let (w, h) = (w as usize, h as usize);
        let px: Vec<u8> = (0..high).flat_map(|y| (0..wide).map(move |x| y * h / high * w + x * w / wide)).flat_map(|i| px[i * 8..i * 8 + 8].to_vec()).collect();
        let halves = px.as_chunks::<2>().0.iter().enumerate().filter(|(i, _)| i % 4 < 3);
        let mut bytes: Vec<u8> = halves.map(|(_, v)| (f16_to_f32(u16::from_le_bytes(*v)) * 255.0 + 0.5) as u8).collect();
        if stills.is_some() {
            for (i, p) in bytes.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                let [x, y] = place.on_canvas([(i % wide) as f32 * size.0 / wide as f32, (i / wide) as f32 * size.1 / high as f32]);
                if (0.0..canvas.0).contains(&x) && (0.0..canvas.1).contains(&y) {
                    *p = paper_at((x / canvas.0 * SAMPLE as f32) as usize);
                }
            }
        }
        file.write_all(&bytes).expect("written");
    }
    if report {
        seen.tell(tour.as_ref(), &heard);
    }
}

/// The steepest step (not slope) there is between the canvas and the window's right side, in the last second and a half of a
/// song; `view`: one of `stage::VIEWS`, of which red and green count.
fn worst_step(kind: inku_audio::testing::Kind, seconds: f64, zoom: f32, view: usize) -> f32 {
    let mut gpu = Gpu::new(inku_gpu::shared_context().expect("a GPU")).expect("pipeline builds");
    let mut anim = Backdrop::new().anim;
    let (w, h, canvas) = (1280.0f32, 800.0f32, (420.0f32, 280.0f32));
    let beside = ((w + canvas.0 * zoom) * 0.5) as usize + 30;
    let place = centred((w, h), 1.0, canvas, zoom);
    stage::look(view);
    let heard = inku_audio::testing::heard(inku_audio::testing::song(kind, seconds as f32));
    let frames = (seconds * 60.0) as usize;
    let mut worst = 0.0f32;
    for frame in 0..frames {
        let sound = &heard[((frame as f64 / 60.0 / EVERY) as usize).min(heard.len() - 1)];
        let look = anim.advance((1.0 / 60.0, 1.0 / 60.0), &place, false, sound, false);
        if frame + 90 < frames || frame % 6 != 0 {
            continue;
        }
        gpu.submit(look.w, look.h, &look.u, false);
        let (w, h, px) = collected(&mut gpu);
        let (w, h) = (w as usize, h as usize);
        let at = |x: usize, y: usize, c: usize| { let i = (y * w + x) * 8 + c * 2; f16_to_f32(u16::from_le_bytes([px[i], px[i + 1]])) };
        for (x, y, c) in (beside..w - 8).flat_map(|x| [(x, h / 2, 0), (x, h / 2, 1), (x, h * 7 / 20, 0), (x, h * 7 / 20, 1)]) {
            let by = |x: usize| (at(x + 4, y, c) - at(x, y, c)).abs();
            worst = worst.max(by(x) - by(x - 4) - by(x + 4));
        }
    }
    worst
}

/// Nothing that goes out from the canvas may begin or end at once: it would be a line round it, seen best zoomed out.
/// So with an echo in the music, and with the colours parted as far as can be set.
#[test]
fn no_seam_runs_round_the_canvas() {
    use inku_audio::testing::Kind;
    use tune::K;
    if inku_gpu::test_context().is_none() {
        return;
    }
    // (What is meant to have edges is left out.)
    (0..tune::KNOBS.len()).filter(|&i| tune::is_auto(i)).for_each(|i| tune::set(i, tune::OFF));
    for (k, v) in [(K::ApartWaves, 0.12), (K::Apart, 1.0), (K::Kick, 3.0), (K::Rings, 0.0), (K::Tears, tune::OFF)] {
        tune::set(k as usize, v);
    }
    let (ripples, inks) = (worst_step(Kind::Ambient, 8.0, 1.0, 3), worst_step(Kind::House, 20.7, 0.3, 5));
    assert!(ripples < 0.02 && inks < 0.02, "ripples step by {ripples}, inks by {inks}");
}

/// How much the picture steps, all along them, where the old window's sides would be after zooming out at once.
fn old_window_seen() -> f32 {
    let mut gpu = Gpu::new(inku_gpu::shared_context().expect("a GPU")).expect("pipeline builds");
    let mut anim = Backdrop::new().anim;
    let (size, canvas, small) = ((1280.0f32, 800.0f32), (420.0f32, 280.0f32), 0.2f32);
    let (before, after) = (centred(size, 1.0, canvas, 1.0), centred(size, 1.0, canvas, small));
    let heard = inku_audio::testing::heard(inku_audio::testing::song(inku_audio::testing::Kind::House, 16.0));
    let (jump, frames) = (14 * 60, 14 * 60 + 3);
    let mut seen = 0.0;
    for frame in 0..frames {
        let sound = &heard[((frame as f64 / 60.0 / EVERY) as usize).min(heard.len() - 1)];
        let look = anim.advance((1.0 / 60.0, 1.0 / 60.0), if frame < jump { &before } else { &after }, false, sound, false);
        if frame + 180 < jump {
            continue; // (the fluid is what the last seconds made it)
        }
        gpu.submit(look.w, look.h, &look.u, false);
        let (w, h, px) = collected(&mut gpu);
        if frame + 1 < frames {
            continue;
        }
        let (w, h) = (w as i32, h as i32);
        let at = |x: i32, y: i32| { let i = ((y * w + x) * 8) as usize; f16_to_f32(u16::from_le_bytes([px[i], px[i + 1]])) };
        let (wide, high) = ((w as f32 * small * 0.5) as i32, (h as f32 * small * 0.5) as i32);
        // (What is alive in the picture steps now up, now down along a line; a seam does so in long stretches.)
        for side in [w / 2 - wide, w / 2 + wide] {
            let steps: Vec<f32> = (h / 2 - high..h / 2 + high).map(|y| at(side + 3, y) - at(side - 3, y)).collect();
            let stretches = steps.as_chunks::<16>().0.iter().map(|c| (c.iter().sum::<f32>() / 16.0).abs());
            seen += stretches.sum::<f32>() / (steps.len() / 16) as f32;
        }
    }
    seen
}

/// The fluid goes on as it was when the view moves far at once: the old window never stands in the new one as a square.
#[test]
fn zooming_out_at_once_leaves_no_square() {
    use tune::K;
    if inku_gpu::test_context().is_none() {
        return;
    }
    // (Only the fluid: lines and figures have edges of their own.)
    (0..tune::KNOBS.len()).filter(|&i| tune::is_auto(i)).for_each(|i| tune::set(i, tune::OFF));
    for (k, v) in [(K::Tears, tune::OFF), (K::FluidLiquid, 0.0), (K::Line, 0.0), (K::Echo, 0.0), (K::Rings, 0.0), (K::Ripples, 0.0)] {
        tune::set(k as usize, v);
    }
    let seen = old_window_seen();
    assert!(seen < 0.04, "the picture steps by {seen} there"); // (0.085 with the square, 0.011 to 0.020 without)
}
