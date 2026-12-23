//! Making series of other series.
//!
//! What stays the same is shared: whole chunks, or else the times or single columns in them.

use std::sync::Arc;

use super::{CHUNK_POINTS, Chunk, Duplicates, Series, SeriesBuilder, check_names};
use crate::Result;
use crate::interrupt::Check;

impl Series {
    /// The series with only the columns at `columns`, in that order. Shares their values.
    pub fn select(&self, columns: &[usize]) -> Result<Series> {
        let names: Arc<[_]> = columns.iter().map(|&c| self.names[c].clone()).collect();
        check_names(&names)?;
        let select = |chunk: &Arc<Chunk>| {
            Arc::new(Chunk {
                times: chunk.times.clone(),
                columns: columns.iter().map(|&c| chunk.columns[c].clone()).collect(),
            })
        };
        let chunks = match columns.iter().copied().eq(0..self.names.len()) {
            true => self.chunks.clone(),
            false => self.chunks.iter().map(select).collect(),
        };
        Ok(Series::from_chunks(names, self.zone, chunks))
    }

    /// The series with other names for its columns, one per column. Shares all chunks.
    pub fn rename(&self, names: Vec<Arc<str>>) -> Result<Series> {
        assert_eq!(names.len(), self.names.len(), "a name per column");
        check_names(&names)?;
        Ok(Series {
            names: names.into(),
            ..self.clone()
        })
    }

    /// Moves the values by `points` points, to later times if positive. The times stay and
    /// are shared; places that get no value are gaps.
    pub fn shift_values(&self, points: i64, check: Check<'_>) -> Result<Series> {
        if points == 0 {
            return Ok(self.clone());
        }
        let mut chunks = Vec::with_capacity(self.chunks.len());
        for (c, chunk) in self.chunks.iter().enumerate() {
            check()?;
            let from = self.start(c) as i128 - i128::from(points);
            let columns = 0..self.names.len();
            chunks.push(Arc::new(Chunk {
                times: chunk.times.clone(),
                columns: columns.map(|i| self.window(i, from, chunk.len())).collect(),
            }));
        }
        Ok(Series::from_chunks(self.names.clone(), self.zone, chunks))
    }

    /// `len` values of `column` from point `from` on, with gaps before the first point and
    /// after the last. Shared if they are those of one chunk.
    pub(super) fn window(&self, column: usize, from: i128, len: usize) -> Arc<Vec<f64>> {
        let points = self.len() as i128;
        let gaps = (-from).clamp(0, len as i128) as usize;
        let start = from.clamp(0, points) as usize;
        let end = (from + len as i128).clamp(0, points) as usize;
        let first = self.ends.partition_point(|&e| e <= start);
        if gaps == 0
            && self.chunks.get(first).is_some_and(|c| c.len() == len)
            && self.start(first) == start
        {
            return self.chunks[first].columns[column].clone();
        }
        let mut values = Vec::with_capacity(len);
        values.resize(gaps, f64::NAN);
        for c in first..self.chunks.len() {
            let at = self.start(c);
            if at >= end {
                break;
            }
            let part = &self.chunks[c].columns[column];
            values.extend_from_slice(&part[start.saturating_sub(at)..(end - at).min(part.len())]);
        }
        values.resize(len, f64::NAN);
        Arc::new(values)
    }

    /// Moves every point to the time that `time` gives for its own. If the points keep their
    /// order, the values are shared; otherwise they are sorted, and `duplicates` settles
    /// points that meet at one time.
    pub fn move_times(
        &self,
        mut time: impl FnMut(i64) -> Result<i64>,
        duplicates: Duplicates,
        check: Check<'_>,
    ) -> Result<Series> {
        let mut last = None;
        let mut ascending = true;
        let mut chunks = Vec::with_capacity(self.chunks.len());
        for chunk in &self.chunks {
            check()?;
            let mut times = Vec::with_capacity(chunk.len());
            for &t in chunk.times.iter() {
                let t = time(t)?;
                ascending &= last.is_none_or(|last| last < t);
                last = Some(t);
                times.push(t);
            }
            chunks.push(Chunk {
                times: Arc::new(times),
                columns: chunk.columns.clone(),
            });
        }
        if ascending {
            let chunks = chunks.into_iter().map(Arc::new).collect();
            return Ok(Series::from_chunks(self.names.clone(), self.zone, chunks));
        }
        let mut builder = SeriesBuilder::new(self.names.iter().cloned())?
            .zone(self.zone)
            .duplicates(duplicates);
        builder.reserve(self.len(), check)?;
        let mut point = vec![0.0; self.names.len()];
        for chunk in &chunks {
            check()?;
            for (i, &t) in chunk.times.iter().enumerate() {
                for (v, column) in point.iter_mut().zip(&chunk.columns) {
                    *v = column[i];
                }
                builder.push(t, &point)?;
            }
        }
        builder.finish_with(check)
    }

    /// The points whose value in `column` passes `keep`. Chunks of which all points do are
    /// shared; the others are copied into full ones.
    pub fn filter(
        &self,
        column: usize,
        keep: impl Fn(f64) -> bool,
        check: Check<'_>,
    ) -> Result<Series> {
        self.keep(|chunk, i| keep(chunk.columns[column][i]), check)
    }

    /// The points that pass `keep`, given as their chunk and place in it.
    pub(super) fn keep(
        &self,
        keep: impl Fn(&Chunk, usize) -> bool,
        check: Check<'_>,
    ) -> Result<Series> {
        let mut chunks = Vec::new();
        // Copied points that do not fill a chunk yet.
        let mut times = Vec::new();
        let mut columns = vec![Vec::new(); self.names.len()];
        let mut kept = Vec::with_capacity(CHUNK_POINTS);
        let flush = |times: &mut Vec<i64>, columns: &mut Vec<Vec<f64>>| {
            (!times.is_empty()).then(|| {
                let columns = columns.iter_mut().map(std::mem::take).collect();
                Arc::new(Chunk::new(std::mem::take(times), columns))
            })
        };
        for chunk in &self.chunks {
            check()?;
            kept.clear();
            kept.extend((0..chunk.len()).filter(|&i| keep(chunk, i)));
            if kept.len() == chunk.len() {
                chunks.extend(flush(&mut times, &mut columns));
                chunks.push(chunk.clone());
                continue;
            }
            let mut rest = &kept[..];
            while !rest.is_empty() {
                let (part, more) = rest.split_at(rest.len().min(CHUNK_POINTS - times.len()));
                times.extend(part.iter().map(|&i| chunk.times[i]));
                for (to, from) in columns.iter_mut().zip(&chunk.columns) {
                    to.extend(part.iter().map(|&i| from[i]));
                }
                if times.len() == CHUNK_POINTS {
                    chunks.extend(flush(&mut times, &mut columns));
                }
                rest = more;
            }
        }
        chunks.extend(flush(&mut times, &mut columns));
        if chunks.len() == self.chunks.len()
            && chunks
                .iter()
                .zip(&self.chunks)
                .all(|(a, b)| Arc::ptr_eq(a, b))
        {
            return Ok(self.clone());
        }
        Ok(Series::from_chunks(self.names.clone(), self.zone, chunks))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Error, Tz};

    const GO: Check<'_> = &|| Ok(());
    const LEN: usize = 3 * CHUNK_POINTS + 10;

    /// Times `0, 10, …`, `a` counting up and `b` down.
    fn two_columns(len: usize) -> Series {
        let mut b = SeriesBuilder::new(["a", "b"])
            .unwrap()
            .zone(Tz::find("Europe/Prague"));
        for i in 0..len {
            b.push(i as i64 * 10, &[i as f64, -(i as f64)]).unwrap();
        }
        b.finish().unwrap()
    }

    /// Chunk by chunk, whether `a` has the times and the column `x` of `b`'s column `y`.
    fn shares(a: &Series, b: &Series, x: usize, y: usize) -> (Vec<bool>, Vec<bool>) {
        let pairs = || a.chunks.iter().zip(&b.chunks);
        (
            pairs()
                .map(|(a, b)| Arc::ptr_eq(&a.times, &b.times))
                .collect(),
            pairs()
                .map(|(a, b)| Arc::ptr_eq(&a.columns[x], &b.columns[y]))
                .collect(),
        )
    }

    #[test]
    fn selecting_shares_the_columns() {
        let s = two_columns(LEN);
        let swapped = s.select(&[1, 0]).unwrap();
        assert_eq!(
            swapped.names().iter().map(|n| &**n).collect::<Vec<_>>(),
            ["b", "a"]
        );
        assert_eq!(swapped.zone(), s.zone());
        assert_eq!(shares(&swapped, &s, 0, 1), (vec![true; 4], vec![true; 4]));
        assert!(swapped.values(0).eq(s.values(1)));
        assert_eq!(s.select(&[1]).unwrap().names().len(), 1);
        let all = s.select(&[0, 1]).unwrap();
        assert!(Arc::ptr_eq(&all.chunks()[3], &s.chunks()[3]));
        assert!(s.select(&[]).is_err() && s.select(&[0, 0]).is_err());
    }

    #[test]
    fn renaming_shares_the_chunks() {
        let s = two_columns(LEN);
        let swapped = s.rename(vec!["b".into(), "a".into()]).unwrap();
        assert_eq!(
            (swapped.column_index("b"), swapped.zone()),
            (Some(0), s.zone())
        );
        assert!(
            swapped
                .chunks()
                .iter()
                .zip(s.chunks())
                .all(|(a, b)| Arc::ptr_eq(a, b))
        );
        assert!(s.rename(vec!["b".into(), "b".into()]).is_err());
    }

    #[test]
    fn values_shift_by_points() {
        const C: i64 = CHUNK_POINTS as i64;
        // With chunks of several lengths too.
        for s in [
            two_columns(LEN),
            two_columns(LEN).slice(5..LEN - 700),
            two_columns(0),
        ] {
            let len = s.len() as i64;
            for n in [
                0,
                1,
                -1,
                7,
                C,
                -C,
                2 * C + 3,
                len - 1,
                1 - len,
                len,
                -len,
                i64::MAX,
                i64::MIN,
            ] {
                let moved = s.shift_values(n, GO).unwrap();
                assert!(moved.times().eq(s.times()), "{n}");
                assert_eq!(moved.zone(), s.zone());
                for c in 0..2 {
                    let old: Vec<f64> = s.values(c).collect();
                    let at = |i: i64| {
                        let from = i128::from(i) - i128::from(n);
                        usize::try_from(from).ok().and_then(|f| old.get(f).copied())
                    };
                    let want = (0..len).map(|i| at(i).unwrap_or(f64::NAN).to_bits());
                    assert!(moved.values(c).map(f64::to_bits).eq(want), "{n}");
                }
            }
        }
        let s = two_columns(LEN);
        assert_eq!(
            shares(&s.shift_values(3, GO).unwrap(), &s, 0, 0),
            (vec![true; 4], vec![false; 4])
        );
        // By a whole chunk, the values of full chunks are shared too.
        let moved = s.shift_values(C, GO).unwrap();
        assert!(Arc::ptr_eq(
            &moved.chunks[1].columns[0],
            &s.chunks[0].columns[0]
        ));
        assert!(Arc::ptr_eq(
            &moved.chunks[2].columns[1],
            &s.chunks[1].columns[1]
        ));
    }

    #[test]
    fn moving_times_shares_the_values() {
        let s = two_columns(LEN);
        let moved = s.move_times(|t| Ok(t + 5), Duplicates::Error, GO).unwrap();
        assert_eq!(
            (moved.first_time(), moved.len(), moved.zone()),
            (Some(5), LEN, s.zone())
        );
        assert_eq!(shares(&moved, &s, 1, 1), (vec![false; 4], vec![true; 4]));

        // Backwards, and all but the first two at one time.
        let back = s.move_times(|t| Ok(-t), Duplicates::Error, GO).unwrap();
        assert!(back.values(0).eq(s.values(0).rev()) && back.zone() == s.zone());
        let meet = |t: i64| Ok(t.min(10));
        assert!(s.move_times(meet, Duplicates::Error, GO).is_err());
        let first = s.move_times(meet, Duplicates::First, GO).unwrap();
        assert!(first.values(0).eq([0.0, 1.0]));
        let last = s.move_times(meet, Duplicates::Last, GO).unwrap();
        assert!(last.values(0).eq([0.0, LEN as f64 - 1.0]));
        let fails = s.move_times(|_| Err(Error::Runtime("no".into())), Duplicates::Last, GO);
        assert!(fails.is_err());
    }

    #[test]
    fn filtering_shares_whole_chunks() {
        let s = two_columns(LEN);
        // The second chunk loses a point, the third all.
        let c = CHUNK_POINTS as f64;
        let kept = |v: f64| v != c + 1.0 && !(2.0 * c..3.0 * c).contains(&v);
        let some = s.filter(0, kept, GO).unwrap();
        assert_eq!(some.len(), LEN - 1 - CHUNK_POINTS);
        assert!(some.values(0).eq(s.values(0).filter(|&v| kept(v))));
        assert!(some.values(1).eq(some.values(0).map(|v| -v)));
        assert!(Arc::ptr_eq(&some.chunks()[0], &s.chunks()[0]));
        assert!(Arc::ptr_eq(&some.chunks()[2], &s.chunks()[3]));

        // Few points of each chunk come together in full ones.
        let s = two_columns(20 * CHUNK_POINTS);
        let few = s.filter(0, |v| v % 7.0 == 3.0, GO).unwrap();
        assert!(few.values(0).eq(s.values(0).filter(|v| v % 7.0 == 3.0)));
        assert_eq!(few.chunks().len(), few.len().div_ceil(CHUNK_POINTS));
        assert_eq!(
            (few.zone(), few.points().next().map(|p| p.time())),
            (s.zone(), Some(30))
        );

        assert!(s.filter(0, |_| false, GO).unwrap().is_empty());
        let all = s.filter(0, |_| true, GO).unwrap();
        assert!(
            all.chunks()
                .iter()
                .zip(s.chunks())
                .all(|(a, b)| Arc::ptr_eq(a, b))
        );
    }

    /// Each stops at the first failing check.
    #[test]
    fn long_work_can_be_stopped() {
        let s = two_columns(LEN);
        let stop: Check<'_> = &|| Err(Error::Cancelled("stop".into()));
        let results = [
            s.shift_values(1, stop),
            s.move_times(Ok, Duplicates::Last, stop),
            s.filter(0, |_| true, stop),
        ];
        assert!(
            results
                .iter()
                .all(|r| matches!(r, Err(Error::Cancelled(_))))
        );
    }
}
