//! Which of many tracks of values over time move together: Pearson's correlation of every pair.
//!
//! * [`Tracks`] holds the values of one column of each series, without gaps.
//! * A pair is compared at the times that both have. What is compared are the changes from one
//!   such time to the next ([`Compare`]), so both changes cover the same time, or the values.
//! * [`Tracks::correlate`] looks at each pair once, and keeps the best of each track. The result
//!   does not depend on the number of threads.
//! * Changes that differ only by rounding are constant. A constant side has no correlation.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
use std::sync::mpsc::{RecvTimeoutError, channel};
use std::time::Duration;

use crate::interrupt::Check;
use crate::{Result, accounting};

/// What of the values is compared.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Compare {
    /// The change as a fraction of the value before. None from a value of 0.
    #[default]
    PctChange,
    /// The natural logarithm of the ratio. None if that is not above 0.
    LogReturn,
    /// The difference.
    Diff,
    /// The values themselves.
    Level,
}

impl Compare {
    /// The change from `before` to `now`; not finite if there is none.
    fn change(self, before: f64, now: f64) -> f64 {
        match self {
            Compare::PctChange => (now - before) / before,
            Compare::LogReturn if before != 0.0 => (now / before).ln(),
            Compare::LogReturn => f64::NAN,
            Compare::Diff => now - before,
            Compare::Level => now,
        }
    }
}

/// How [`Tracks::correlate`] compares, and what it keeps.
#[derive(Clone, Copy, Debug)]
pub struct Correlate {
    pub compare: Compare,
    /// The fewest changes, or values, that a pair must have in common. At least 2 count.
    pub min_points: usize,
    /// The lowest correlation to keep.
    pub min_correlation: f64,
    /// A pair is kept if it is among so many of the highest of either track.
    pub top_k: usize,
}

/// Two tracks and how they move together.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Correlated {
    /// The tracks by their numbers, the lower one first.
    pub pair: (u32, u32),
    /// From -1 to 1.
    pub correlation: f64,
    /// How many changes, or values, were compared.
    pub points: usize,
}

struct Track {
    /// Ascending. Tracks with the same times share them.
    times: Arc<[i64]>,
    values: Vec<f64>,
}

/// Values over time, to be compared with each other.
#[derive(Default)]
pub struct Tracks {
    tracks: Vec<Track>,
    times: HashMap<Arc<[i64]>, ()>,
}

impl Tracks {
    /// Adds a track, whose number is that of those before it. The times ascend, and there is a
    /// finite value for each.
    pub fn push(&mut self, times: Vec<i64>, values: Vec<f64>) {
        assert_eq!(times.len(), values.len(), "a value for each time");
        let times = match self.times.get_key_value(&times[..]) {
            Some((same, ())) => same.clone(),
            None => {
                let times: Arc<[i64]> = times.into();
                self.times.insert(times.clone(), ());
                times
            }
        };
        self.tracks.push(Track { times, values });
    }

    pub fn len(&self) -> usize {
        self.tracks.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tracks.is_empty()
    }

    /// The pairs that `how` keeps: by the lower number, then the highest correlation first, then
    /// by the higher number. Uses up to `threads` threads. This one calls `check` meanwhile.
    pub fn correlate(
        &self,
        how: &Correlate,
        threads: usize,
        check: Check<'_>,
    ) -> Result<Vec<Correlated>> {
        let mut prepared = Vec::with_capacity(self.len());
        for track in &self.tracks {
            check()?;
            prepared.push(Prepared::of(track, how.compare));
        }
        let work = Work {
            tracks: &self.tracks,
            prepared,
            how,
            next: AtomicUsize::new(0),
            held: AtomicUsize::new(0),
        };
        let threads = threads.clamp(1, self.len().max(1));
        let found = match threads {
            1 => vec![work.run(check)?],
            _ => work.on_threads(threads, check)?,
        };

        let mut pairs = Vec::new();
        let mut found: Vec<_> = found.into_iter().map(Vec::into_iter).collect();
        for track in 0..self.len() {
            let mut best = Best::default();
            for part in &mut found {
                for candidate in part.next().unwrap_or_default().0 {
                    best.add(candidate.0, how.top_k);
                }
            }
            let track = track as u32;
            pairs.extend(best.0.into_iter().map(|c| Correlated {
                pair: (track.min(c.0.other), track.max(c.0.other)),
                correlation: c.0.correlation,
                points: c.0.points,
            }));
            if track % 1024 == 0 {
                check()?;
            }
        }
        pairs.sort_unstable_by(|a, b| {
            let by = a.pair.0.cmp(&b.pair.0);
            by.then(b.correlation.total_cmp(&a.correlation))
                .then(a.pair.1.cmp(&b.pair.1))
        });
        // Both tracks may have kept a pair.
        pairs.dedup_by_key(|p| p.pair);
        Ok(pairs)
    }
}

/// What is worked out once for a track.
struct Prepared {
    /// Rounding makes changes differ by about this much.
    noise: f64,
    /// The changes less their mean, divided by their length as a vector, so that the
    /// correlation with another track of the same times is a sum of products. `None` if some
    /// changes are missing, or if they are constant.
    unit: Option<Vec<f64>>,
}

impl Prepared {
    fn of(track: &Track, compare: Compare) -> Prepared {
        let mut changes: Vec<f64> = match compare {
            Compare::Level => track.values.clone(),
            _ => {
                let pairs = track.values.windows(2);
                pairs.map(|v| compare.change(v[0], v[1])).collect()
            }
        };
        let largest = |values: &[f64]| {
            let finite = values.iter().filter(|v| v.is_finite());
            finite.fold(0.0, |a: f64, v| a.max(v.abs()))
        };
        // Differences have the rounding errors of the values, and ratios those of numbers near 1.
        let noise = 8.0
            * f64::EPSILON
            * match compare {
                Compare::Diff | Compare::Level => largest(&track.values),
                Compare::PctChange | Compare::LogReturn => 1.0 + largest(&changes),
            };
        let whole = changes.iter().all(|c| c.is_finite());
        let length = whole.then(|| center(&mut changes, noise)).flatten();
        let unit = length.map(|length| {
            changes.iter_mut().for_each(|c| *c /= length);
            changes
        });
        Prepared { noise, unit }
    }
}

/// Takes the mean off `values` and gives the length of the rest as a vector. `None` if they are
/// all the same but for `noise`, or too large to add up.
fn center(values: &mut [f64], noise: f64) -> Option<f64> {
    let count = values.len() as f64;
    let mean = values.iter().sum::<f64>() / count;
    values.iter_mut().for_each(|v| *v -= mean);
    let length = product(values, values).sqrt();
    (length.is_finite() && length > noise * count.sqrt()).then_some(length)
}

/// The sum of the products, in eight sums side by side.
fn product(a: &[f64], b: &[f64]) -> f64 {
    let mut sums = [0.0; 8];
    let (a, b) = (a.chunks_exact(8), b.chunks_exact(8));
    let rest: f64 = a
        .remainder()
        .iter()
        .zip(b.remainder())
        .map(|(a, b)| a * b)
        .sum();
    for (a, b) in a.zip(b) {
        for i in 0..8 {
            sums[i] += a[i] * b[i];
        }
    }
    sums.iter().sum::<f64>() + rest
}

/// A track that goes well with another one.
#[derive(Clone, Copy)]
struct Candidate {
    correlation: f64,
    other: u32,
    points: usize,
}

/// Candidates in order: the smallest one is the best, so that a heap has the worst on top.
struct Ranked(Candidate);

impl Ord for Ranked {
    fn cmp(&self, o: &Ranked) -> Ordering {
        let by = o.0.correlation.total_cmp(&self.0.correlation);
        by.then(self.0.other.cmp(&o.0.other))
    }
}

impl PartialOrd for Ranked {
    fn partial_cmp(&self, o: &Ranked) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}

impl PartialEq for Ranked {
    fn eq(&self, o: &Ranked) -> bool {
        self.cmp(o).is_eq()
    }
}

impl Eq for Ranked {}

/// The best candidates of a track.
#[derive(Default)]
struct Best(BinaryHeap<Ranked>);

impl Best {
    /// Keeps `candidate` if it is among the best `most`. Whether there is one more then.
    fn add(&mut self, candidate: Candidate, most: usize) -> bool {
        let candidate = Ranked(candidate);
        if self.0.len() < most {
            self.0.push(candidate);
            return true;
        }
        if let Some(mut worst) = self.0.peek_mut()
            && candidate < *worst
        {
            *worst = candidate;
        }
        false
    }
}

/// The comparison of all pairs, shared by the threads.
struct Work<'a> {
    tracks: &'a [Track],
    prepared: Vec<Prepared>,
    how: &'a Correlate,
    /// The next track to compare with all after it.
    next: AtomicUsize,
    /// The candidates that all threads keep.
    held: AtomicUsize,
}

impl Work<'_> {
    /// Compares tracks with all after them until none is left. Gives the best of each track.
    fn run(&self, check: Check<'_>) -> Result<Vec<Best>> {
        /// How many points are compared between two checks.
        const POINTS: usize = 1 << 18;
        let mut best: Vec<Best> = self.tracks.iter().map(|_| Best::default()).collect();
        let (mut a, mut b) = (Vec::new(), Vec::new());
        let mut unchecked = 0;
        loop {
            let i = self.next.fetch_add(1, Relaxed);
            if i >= self.tracks.len() {
                return Ok(best);
            }
            let mut held = 0;
            for j in i + 1..self.tracks.len() {
                unchecked += self.tracks[i].times.len() + self.tracks[j].times.len() + 64;
                if unchecked >= POINTS {
                    check()?;
                    unchecked = 0;
                }
                let Some((correlation, points)) = self.pair(i, j, &mut a, &mut b) else {
                    continue;
                };
                if correlation < self.how.min_correlation {
                    continue;
                }
                for (track, other) in [(i, j), (j, i)] {
                    let candidate = Candidate {
                        correlation,
                        other: other as u32,
                        points,
                    };
                    held += usize::from(best[track].add(candidate, self.how.top_k));
                }
            }
            self.held.fetch_add(held, Relaxed);
        }
    }

    /// [`Self::run`] on threads of its own, while this one calls `check`.
    fn on_threads(&self, threads: usize, check: Check<'_>) -> Result<Vec<Vec<Best>>> {
        let stop = AtomicBool::new(false);
        let stopped = || match stop.load(Relaxed) {
            // The error of `check` is the one that is given.
            true => Err(crate::Error::Cancelled(String::new())),
            false => Ok(()),
        };
        std::thread::scope(|scope| {
            let (running, done) = channel::<()>();
            let threads: Vec<_> = (0..threads)
                .map(|_| {
                    let running = running.clone();
                    let stopped = &stopped;
                    scope.spawn(move || {
                        let _running = running;
                        self.run(stopped)
                    })
                })
                .collect();
            drop(running);
            while let Err(RecvTimeoutError::Timeout) = done.recv_timeout(Duration::from_millis(5)) {
                // Memory counts for the thread that takes it, but it is this query's.
                let held = self.held.load(Relaxed) * size_of::<Candidate>();
                let _held = accounting::charge(held);
                if let Err(e) = check() {
                    stop.store(true, Relaxed);
                    return Err(e);
                }
            }
            threads
                .into_iter()
                .map(|t| t.join().unwrap_or_else(|p| std::panic::resume_unwind(p)))
                .collect()
        })
    }

    /// The correlation of tracks `i` and `j`, and of how many points. `a` and `b` are room for
    /// their changes.
    fn pair(&self, i: usize, j: usize, a: &mut Vec<f64>, b: &mut Vec<f64>) -> Option<(f64, usize)> {
        let least = self.how.min_points.max(2);
        let (one, two) = (&self.prepared[i], &self.prepared[j]);
        if Arc::ptr_eq(&self.tracks[i].times, &self.tracks[j].times)
            && let (Some(x), Some(y)) = (&one.unit, &two.unit)
        {
            let correlation = product(x, y).clamp(-1.0, 1.0);
            return (x.len() >= least).then_some((correlation, x.len()));
        }
        a.clear();
        b.clear();
        self.common_changes(&self.tracks[i], &self.tracks[j], a, b);
        if a.len() < least {
            return None;
        }
        let lengths = center(a, one.noise)? * center(b, two.noise)?;
        let correlation = product(a, b) / lengths;
        correlation
            .is_finite()
            .then(|| (correlation.clamp(-1.0, 1.0), a.len()))
    }

    /// The changes of two tracks between the times that both have, where both have one.
    fn common_changes(&self, one: &Track, two: &Track, a: &mut Vec<f64>, b: &mut Vec<f64>) {
        let compare = self.how.compare;
        let (mut i, mut j) = (0, 0);
        let mut before = None;
        while let (Some(s), Some(t)) = (one.times.get(i), two.times.get(j)) {
            if s == t {
                let now = (one.values[i], two.values[j]);
                // A level needs none before it.
                if let Some(old) = before.or((compare == Compare::Level).then_some(now)) {
                    let (old, now): ((f64, f64), _) = (old, now);
                    let x = compare.change(old.0, now.0);
                    let y = compare.change(old.1, now.1);
                    if x.is_finite() && y.is_finite() {
                        a.push(x);
                        b.push(y);
                    }
                }
                before = Some(now);
            }
            (i, j) = (i + usize::from(s <= t), j + usize::from(t <= s));
        }
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::collections::BTreeMap;

    use super::*;
    use crate::Error;

    const GO: Check<'_> = &|| Ok(());
    const ALL: Correlate = Correlate {
        compare: Compare::PctChange,
        min_points: 2,
        min_correlation: -1.0,
        top_k: usize::MAX,
    };

    fn random(state: &mut u64) -> f64 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        (*state >> 33) as f64 / (1u64 << 31) as f64
    }

    /// Prices that go up and down, each partly with the market; `missing` is how often a time is.
    fn market(state: &mut u64, tracks: usize, points: i64, missing: f64) -> Tracks {
        let moves: Vec<f64> = (0..points).map(|_| random(state) - 0.5).collect();
        let mut all = Tracks::default();
        for _ in 0..tracks {
            let with = random(state);
            let mut price = 100.0;
            let (mut times, mut values) = (Vec::new(), Vec::new());
            for t in 0..points {
                let own = random(state) - 0.5;
                price *= 1.0 + 0.02 * (with * moves[t as usize] + (1.0 - with) * own);
                if random(state) >= missing {
                    times.push(t);
                    values.push(price);
                }
            }
            all.push(times, values);
        }
        all
    }

    /// The textbook formula over a map of times.
    fn plain(a: &Track, b: &Track, compare: Compare) -> Option<(f64, usize)> {
        let map = |t: &Track| -> BTreeMap<i64, f64> {
            t.times
                .iter()
                .copied()
                .zip(t.values.iter().copied())
                .collect()
        };
        let (a, b) = (map(a), map(b));
        let both: Vec<(f64, f64)> = a
            .iter()
            .filter_map(|(t, &x)| b.get(t).map(|&y| (x, y)))
            .collect();
        let changes: Vec<(f64, f64)> = match compare {
            Compare::Level => both,
            _ => both
                .windows(2)
                .map(|w| {
                    (
                        compare.change(w[0].0, w[1].0),
                        compare.change(w[0].1, w[1].1),
                    )
                })
                .collect(),
        };
        let n = changes.len() as f64;
        let mean = |f: fn(&(f64, f64)) -> f64| changes.iter().map(f).sum::<f64>() / n;
        let (mx, my) = (mean(|c| c.0), mean(|c| c.1));
        let sum = |f: &dyn Fn(&(f64, f64)) -> f64| changes.iter().map(f).sum::<f64>();
        let xy = sum(&|c| (c.0 - mx) * (c.1 - my));
        let (xx, yy) = (sum(&|c| (c.0 - mx).powi(2)), sum(&|c| (c.1 - my).powi(2)));
        (changes.len() >= 2).then(|| (xy / (xx * yy).sqrt(), changes.len()))
    }

    #[test]
    fn every_pair_once_as_the_formula_gives() {
        let state = &mut 7;
        for missing in [0.0, 0.3] {
            let tracks = market(state, 12, 200, missing);
            for compare in [
                Compare::PctChange,
                Compare::LogReturn,
                Compare::Diff,
                Compare::Level,
            ] {
                let how = Correlate { compare, ..ALL };
                let mut found = tracks.correlate(&how, 1, GO).unwrap();
                assert_eq!(found.len(), 12 * 11 / 2);
                found.sort_by_key(|p| p.pair);
                found.dedup_by_key(|p| p.pair);
                assert_eq!(found.len(), 12 * 11 / 2);
                for p in found {
                    let (a, b) = (p.pair.0 as usize, p.pair.1 as usize);
                    let want = plain(&tracks.tracks[a], &tracks.tracks[b], compare).unwrap();
                    assert!((p.correlation - want.0).abs() < 1e-9, "{p:?} {want:?}");
                    assert_eq!(p.points, want.1);
                }
            }
        }
    }

    /// The best of each, against sorting all pairs, and the same on any number of threads.
    #[test]
    fn keeps_the_best_of_either() {
        let state = &mut 3;
        for (missing, top_k, min_correlation) in [(0.0, 3, -1.0), (0.2, 1, 0.1), (0.2, 5, 0.3)] {
            let tracks = market(state, 40, 60, missing);
            let how = Correlate {
                top_k,
                min_correlation,
                ..ALL
            };
            let mut all = tracks.correlate(&ALL, 1, GO).unwrap();
            all.retain(|p| p.correlation >= min_correlation);
            let best = |track: u32| {
                let mut own: Vec<&Correlated> = all
                    .iter()
                    .filter(|p| p.pair.0 == track || p.pair.1 == track)
                    .collect();
                let other = |p: &Correlated| p.pair.0 + p.pair.1 - track;
                own.sort_by(|a, b| {
                    let by = b.correlation.total_cmp(&a.correlation);
                    by.then(other(a).cmp(&other(b)))
                });
                own.truncate(top_k);
                own.into_iter().map(|p| p.pair).collect::<Vec<_>>()
            };
            let kept: Vec<_> = (0..40).flat_map(best).collect();
            let want: Vec<_> = all
                .iter()
                .filter(|p| kept.contains(&p.pair))
                .copied()
                .collect();
            for threads in [1, 2, 7] {
                assert_eq!(tracks.correlate(&how, threads, GO).unwrap(), want);
            }
        }
    }

    #[test]
    fn constant_missing_and_few_values() {
        let times = |n: i64| (0..n).collect::<Vec<_>>();
        let up: Vec<f64> = (0..20).map(|i| 100.0 * 1.01f64.powi(i)).collect();
        let line: Vec<f64> = (0..20).map(|i| 1e6 + 0.1 * f64::from(i)).collect();
        let wave: Vec<f64> = (0..20).map(|i| 100.0 + f64::from(i % 3)).collect();
        let zeros: Vec<f64> = (0..20).map(|i| f64::from(i % 2)).collect();
        let count = |a: &[f64], b: &[f64], compare| {
            let mut t = Tracks::default();
            t.push(times(20), a.to_vec());
            t.push(times(b.len() as i64), b.to_vec());
            let how = Correlate { compare, ..ALL };
            let found = t.correlate(&how, 1, GO).unwrap();
            found.first().map(|p| p.points)
        };
        // The same growth or step each time, but for rounding.
        assert_eq!(count(&up, &wave, Compare::PctChange), None);
        assert_eq!(count(&up, &wave, Compare::LogReturn), None);
        assert_eq!(count(&up, &wave[..19], Compare::PctChange), None);
        assert_eq!(count(&line, &wave, Compare::Diff), None);
        assert_eq!(count(&[5.0; 20], &wave, Compare::Level), None);
        assert_eq!(count(&up, &wave, Compare::Level), Some(20));
        assert_eq!(count(&up, &wave, Compare::Diff), Some(19));
        // Only from 1 to 0 is there a change as a fraction, which is always -1.
        assert_eq!(count(&zeros, &wave, Compare::PctChange), None);
        assert_eq!(count(&zeros, &wave, Compare::Diff), Some(19));
        assert_eq!(count(&wave, &wave[..2], Compare::PctChange), None);
        assert_eq!(count(&wave, &wave[..3], Compare::PctChange), Some(2));
        assert_eq!(count(&wave, &[], Compare::Level), None);
        assert!(Tracks::default().correlate(&ALL, 4, GO).unwrap().is_empty());
    }

    #[test]
    fn can_be_stopped() {
        let tracks = market(&mut 1, 200, 3000, 0.1);
        for threads in [1, 3] {
            let calls = Cell::new(0);
            let error = tracks.correlate(&ALL, threads, &|| {
                calls.set(calls.get() + 1);
                match calls.get() > 201 {
                    true => Err(Error::Timeout("late".into())),
                    false => Ok(()),
                }
            });
            assert!(matches!(error, Err(Error::Timeout(m)) if m == "late"));
        }
    }
}
