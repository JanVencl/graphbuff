//! One series of many that come one after another, without keeping them all.
//!
//! * [`Gather`] holds a running result, and the series that came since. Once those have as many
//!   points as the result, they go into it together. So it holds about twice the result at most,
//!   and the work does not grow with the square of the number of series.
//! * Averages, and sums that leave out what is missing, run as two columns each: the sum, and the
//!   number of values in it.

use std::sync::Arc;

use super::join::{Next, joined_times};
use super::{Chunk, Fill, Join, Overlap, Series};
use crate::interrupt::Check;
use crate::tz::Tz;
use crate::{Error, Result};

/// What a sum or average of series does at a time where one of them has no value.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Missing {
    /// The result is a gap there.
    #[default]
    Gap,
    /// Times that not all series have are left out. A gap in one gives a gap.
    Drop,
    /// The last value of the series counts, whether a gap or no point follows it. Before its
    /// first value the result is a gap.
    Previous,
    /// The values that are there count.
    Skip,
}

/// What [`Gather`] makes of its series.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gathering {
    /// [`Series::merge`], in the order in which they come.
    Merge(Overlap),
    /// Per time and column, the sum. All series must have the same columns.
    Sum(Missing),
    /// The average.
    Avg(Missing),
}

/// How the running result goes on.
#[derive(Clone, Copy, PartialEq)]
enum Step {
    Merge(Overlap),
    /// Sums and counts ([`counted`]).
    Count,
    Together(Missing),
}

/// See the [module docs](self).
///
/// If all series have the same columns in the same order, so has the result. Otherwise its columns
/// are in the order of their names, so that it does not depend on which series comes first.
pub struct Gather {
    gathering: Gathering,
    /// The names in the first series.
    names: Option<Arc<[Arc<str>]>>,
    /// Whether one had other names, or another order.
    names_differ: bool,
    /// The running result.
    so_far: Option<Series>,
    /// Those that came since, and how many points they have.
    waiting: Vec<Series>,
    points: usize,
    series: usize,
}

impl Gather {
    pub fn new(gathering: Gathering) -> Gather {
        Gather {
            gathering,
            names: None,
            names_differ: false,
            so_far: None,
            waiting: Vec::new(),
            points: 0,
            series: 0,
        }
    }

    fn step(&self) -> Step {
        match self.gathering {
            // An infinite sum less itself has no value, which a sum alone could not tell from
            // no value so far.
            Gathering::Merge(Overlap::Sum | Overlap::Avg)
            | Gathering::Sum(Missing::Skip)
            | Gathering::Avg(Missing::Skip) => Step::Count,
            Gathering::Merge(overlap) => Step::Merge(overlap),
            Gathering::Sum(missing) | Gathering::Avg(missing) => Step::Together(missing),
        }
    }

    /// Adds the next series. Its time zone does not matter.
    pub fn add(&mut self, s: &Series, check: Check<'_>) -> Result<()> {
        let names = self.names.get_or_insert_with(|| s.names.clone());
        let mut s = s.clone();
        if *names != s.names {
            self.names_differ = true;
            if !matches!(self.gathering, Gathering::Merge(_)) {
                s = s.select(&same_columns(names, &s.names)?)?;
            }
        }
        match self.step() {
            Step::Count => s = counted(&s, check)?,
            Step::Together(Missing::Previous) => {
                let columns: Vec<usize> = (0..s.names.len()).collect();
                s = s.fill(&columns, Fill::Previous, usize::MAX, check)?;
            }
            _ => {}
        }
        self.series += 1;
        // One without points takes memory too.
        self.points += s.len().max(1);
        self.waiting.push(s);
        if self.points >= self.so_far.as_ref().map_or(0, Series::len) {
            self.settle(check)?;
        }
        Ok(())
    }

    /// Puts the waiting series into the result.
    fn settle(&mut self, check: Check<'_>) -> Result<()> {
        let series: Vec<&Series> = self.so_far.iter().chain(&self.waiting).collect();
        let result = match (&series[..], self.step()) {
            ([], _) => return Ok(()),
            (&[one], _) => one.clone(),
            (_, Step::Merge(overlap)) => Series::merge(&series, overlap, None, check)?,
            (_, Step::Count) => {
                let sums = Series::merge(&series, Overlap::Sum, None, check)?;
                mark_no_numbers(&sums, check)?
            }
            (_, Step::Together(missing)) => add_up(&series, missing, check)?,
        };
        self.so_far = Some(result);
        self.waiting.clear();
        self.points = 0;
        Ok(())
    }

    /// The result, with the time zone `zone`; `None` if no series came.
    pub fn finish(mut self, zone: Option<Tz>, check: Check<'_>) -> Result<Option<Series>> {
        self.settle(check)?;
        let step = self.step();
        let Some(mut s) = self.so_far else {
            return Ok(None);
        };
        let average = matches!(
            self.gathering,
            Gathering::Avg(_) | Gathering::Merge(Overlap::Avg)
        );
        if step == Step::Count {
            s = uncounted(&s, average, check)?;
        } else if average {
            let n = self.series as f64;
            s = s.map(|v| v / n, check)?;
        }
        if self.names_differ {
            let mut columns: Vec<usize> = (0..s.names.len()).collect();
            columns.sort_by(|&a, &b| s.names[a].cmp(&s.names[b]));
            s = s.select(&columns)?;
        }
        s.zone = zone;
        Ok(Some(s))
    }
}

/// Where the columns called `names` are among `others`, which must be the same in any order.
fn same_columns(names: &[Arc<str>], others: &[Arc<str>]) -> Result<Vec<usize>> {
    let lacks = |name: &str| {
        Error::Runtime(format!(
            "the series have different columns: some have `{name}` and others do not"
        ))
    };
    if let Some(name) = others.iter().find(|n| !names.contains(n)) {
        return Err(lacks(name));
    }
    let place = |name: &Arc<str>| {
        let place = others.iter().position(|n| n == name);
        place.ok_or_else(|| lacks(name))
    };
    names.iter().map(place).collect()
}

/// The sum per column of `series`, which have the same columns, as `missing` tells. For
/// [`Missing::Previous`], only the gaps before their first values are left in them.
fn add_up(series: &[&Series], missing: Missing, check: Check<'_>) -> Result<Series> {
    let (how, fill) = match missing {
        Missing::Drop => (Join::Inner, None),
        // The sum so far changes only at its own times too, so it can go on in the same way.
        Missing::Previous => (Join::Outer, Some(Fill::Previous)),
        Missing::Gap | Missing::Skip => (Join::Outer, None),
    };
    let times = joined_times(series, how, check)?;
    let mut nexts: Vec<Next<'_>> = series.iter().map(|s| Next::new(s)).collect();
    let mut chunks = Vec::with_capacity(times.len());
    let mut columns = Vec::new();
    for times in times {
        let mut sums: Vec<Arc<Vec<f64>>> = Vec::new();
        for next in &mut nexts {
            check()?;
            columns.clear();
            next.columns(&times, fill, &mut columns);
            if sums.is_empty() {
                sums.append(&mut columns);
                continue;
            }
            for (sum, column) in sums.iter_mut().zip(&columns) {
                let sum = Arc::make_mut(sum).iter_mut();
                sum.zip(column.iter()).for_each(|(sum, v)| *sum += v);
            }
        }
        chunks.push(Arc::new(Chunk {
            times,
            columns: sums,
        }));
    }
    Ok(Series::from_chunks(series[0].names.clone(), None, chunks))
}

/// What the names of the columns with sums and with counts start with ([`counted`]).
const SUM: char = '+';
const COUNT: char = '#';

/// `s` with a column of counts for each of its own: 1 where it has a value, and otherwise a gap.
/// Both can be added up with [`Series::merge`].
fn counted(s: &Series, check: Check<'_>) -> Result<Series> {
    let marked = |mark: char| s.names.iter().map(move |n| format!("{mark}{n}").into());
    let names: Vec<Arc<str>> = marked(SUM).chain(marked(COUNT)).collect();
    let mut ones: Arc<Vec<f64>> = Arc::default();
    let mut chunks = Vec::with_capacity(s.chunks.len());
    for chunk in &s.chunks {
        check()?;
        let mut columns = chunk.columns.clone();
        for values in &chunk.columns {
            columns.push(match values.iter().fold(false, |any, v| any | v.is_nan()) {
                true => {
                    let count = |v: &f64| if v.is_nan() { f64::NAN } else { 1.0 };
                    Arc::new(values.iter().map(count).collect())
                }
                false => {
                    if ones.len() != values.len() {
                        ones = Arc::new(vec![1.0; values.len()]);
                    }
                    ones.clone()
                }
            });
        }
        let times = chunk.times.clone();
        chunks.push(Arc::new(Chunk { times, columns }));
    }
    Ok(Series::from_chunks(names.into(), None, chunks))
}

/// The places of each column of sums and of its counts in `s`.
fn sums_and_counts(s: &Series) -> Vec<(usize, usize)> {
    let sums = s.names.iter().enumerate();
    let sums = sums.filter_map(|(c, name)| Some((c, name.strip_prefix(SUM)?)));
    sums.map(|(c, name)| {
        let count = s.column_index(&format!("{COUNT}{name}"));
        (c, count.expect("a count for each sum"))
    })
    .collect()
}

/// `sums` with an infinite count where a sum is no number, so that it stays so whatever comes.
fn mark_no_numbers(sums: &Series, check: Check<'_>) -> Result<Series> {
    let pairs = sums_and_counts(sums);
    let mut chunks = Vec::with_capacity(sums.chunks.len());
    for chunk in &sums.chunks {
        check()?;
        let mut chunk = chunk.clone();
        for &(sum, count) in &pairs {
            let lost = |(sum, count): (&f64, &f64)| sum.is_nan() & !count.is_nan();
            let mut both = chunk.columns[sum].iter().zip(chunk.columns[count].iter());
            if !both.any(lost) {
                continue;
            }
            let both = chunk.columns[sum].iter().zip(chunk.columns[count].iter());
            let counts = both.map(|(sum, count)| match lost((sum, count)) {
                true => f64::INFINITY,
                false => *count,
            });
            let counts = Arc::new(counts.collect());
            Arc::make_mut(&mut chunk).columns[count] = counts;
        }
        chunks.push(chunk);
    }
    Ok(Series::from_chunks(sums.names.clone(), None, chunks))
}

/// The sums, or averages, that `s` has ([`counted`]).
fn uncounted(s: &Series, average: bool, check: Check<'_>) -> Result<Series> {
    let pairs = sums_and_counts(s);
    let names = pairs
        .iter()
        .map(|&(sum, _)| s.names[sum][SUM.len_utf8()..].into());
    let mut chunks = Vec::with_capacity(s.chunks.len());
    for chunk in &s.chunks {
        check()?;
        let column = |&(sum, count): &(usize, usize)| {
            let (sums, counts) = (&chunk.columns[sum], &chunk.columns[count]);
            if counts.iter().all(|&n| n == 1.0) {
                return sums.clone();
            }
            let value = |(&sum, &n): (&f64, &f64)| match (n.is_finite(), average) {
                (false, _) => f64::NAN,
                (true, false) => sum,
                (true, true) => sum / n,
            };
            Arc::new(sums.iter().zip(counts.iter()).map(value).collect())
        };
        chunks.push(Arc::new(Chunk {
            times: chunk.times.clone(),
            columns: pairs.iter().map(column).collect(),
        }));
    }
    Ok(Series::from_chunks(names.collect(), None, chunks))
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::super::merge::tests::{random, sample, table};
    use super::*;
    use crate::SeriesBuilder;

    const GO: Check<'_> = &|| Ok(());
    const MISSING: [Missing; 4] = [
        Missing::Gap,
        Missing::Drop,
        Missing::Previous,
        Missing::Skip,
    ];

    fn gather(gathering: Gathering, series: &[Series]) -> Series {
        let mut g = Gather::new(gathering);
        for s in series {
            g.add(s, GO).unwrap();
        }
        g.finish(None, GO).unwrap().expect("a series")
    }

    /// The value of column `name` of `s` that counts at `time`.
    fn value(s: &Series, name: &str, time: i64, missing: Missing) -> Option<f64> {
        let c = s.column_index(name).unwrap();
        let there = |v: &f64| !v.is_nan();
        match missing {
            Missing::Previous => {
                let points = s.points().take_while(|p| p.time() <= time);
                points.map(|p| p.value(c)).filter(there).last()
            }
            _ => {
                let at = s.position(time).ok()?;
                Some(s.get(at).unwrap().value(c)).filter(there)
            }
        }
    }

    /// Some series of whole numbers with shared times, some with the columns in another order.
    fn some_series(state: &mut u64) -> Vec<Series> {
        let n = 1 + random(state, 12);
        (0..n)
            .map(|_| {
                let orders: [&[&str]; 2] = [&["b", "a"], &["a", "b"]];
                let columns = orders[usize::from(random(state, 6) == 0)];
                let points = [0, 1, 30, 300][random(state, 4) as usize];
                sample(state, columns, points)
            })
            .collect()
    }

    #[test]
    fn sums_and_averages_as_a_plain_model() {
        let state = &mut 21;
        for round in 0..60 {
            let series = some_series(state);
            for missing in MISSING {
                let all: BTreeSet<i64> = series.iter().flat_map(Series::times).collect();
                let has = |s: &Series, t: i64| s.position(t).is_ok();
                let times: Vec<i64> = (all.into_iter())
                    .filter(|&t| missing != Missing::Drop || series.iter().all(|s| has(s, t)))
                    .collect();
                for average in [false, true] {
                    let gathering = match average {
                        true => Gathering::Avg(missing),
                        false => Gathering::Sum(missing),
                    };
                    let got = gather(gathering, &series);
                    let of = |name: &Arc<str>, t: i64| {
                        let values = series.iter().map(|s| value(s, name, t, missing));
                        let there: Vec<f64> = values.flatten().collect();
                        let whole = there.len() == series.len() || missing == Missing::Skip;
                        let n = if average { there.len() as f64 } else { 1.0 };
                        (whole && !there.is_empty()).then(|| there.iter().sum::<f64>() / n)
                    };
                    let row = |&t: &i64| (t, got.names().iter().map(|n| of(n, t)).collect());
                    let want: Vec<(i64, Vec<Option<f64>>)> = times.iter().map(row).collect();
                    assert!(table(&got) == want, "round {round}, {gathering:?}");
                    // In any order of the series: whole numbers have no rounding errors.
                    let mut turned = series.clone();
                    turned.reverse();
                    assert!(
                        gather(gathering, &turned) == got,
                        "round {round}, {gathering:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn merging_one_by_one_is_merging_all() {
        let state = &mut 8;
        for round in 0..60 {
            let mut series = some_series(state);
            if round % 2 == 0 {
                series.push(sample(state, &["c"], 40));
            }
            let refs: Vec<&Series> = series.iter().collect();
            for overlap in [
                Overlap::Last,
                Overlap::First,
                Overlap::Sum,
                Overlap::Avg,
                Overlap::Min,
                Overlap::Max,
            ] {
                let got = gather(Gathering::Merge(overlap), &series);
                let want = Series::merge(&refs, overlap, None, GO).unwrap();
                let places = got.names().iter().map(|n| want.column_index(n).unwrap());
                let want = want.select(&places.collect::<Vec<_>>()).unwrap();
                assert_eq!(got, want, "round {round}, {overlap:?}");
            }
        }
    }

    #[test]
    fn a_sum_without_a_value_is_not_a_missing_one() {
        let one = |v: f64| {
            let mut b = SeriesBuilder::new(["a"]).unwrap();
            b.push(1, &[v]).unwrap();
            b.finish().unwrap()
        };
        let inf = f64::INFINITY;
        for order in [[inf, -inf, 5.0], [inf, 5.0, -inf], [5.0, inf, -inf]] {
            let series = order.map(one);
            for gathering in [
                Gathering::Sum(Missing::Skip),
                Gathering::Merge(Overlap::Avg),
            ] {
                let got = gather(gathering, &series);
                assert!(got.values(0).all(f64::is_nan), "{order:?}, {gathering:?}");
            }
        }
        let got = gather(Gathering::Sum(Missing::Skip), &[one(inf), one(5.0)]);
        assert!(got.values(0).all(|v| v == inf));
    }

    #[test]
    fn times_are_shared_and_little_waits() {
        let s = sample(&mut 3, &["a"], 4000);
        let mut g = Gather::new(Gathering::Sum(Missing::Gap));
        for _ in 0..50 {
            g.add(&s, GO).unwrap();
            assert!(g.points <= g.so_far.as_ref().unwrap().len());
        }
        let sum = g.finish(None, GO).unwrap().unwrap();
        let mut chunks = sum.chunks.iter().zip(&s.chunks);
        assert!(chunks.all(|(a, b)| Arc::ptr_eq(&a.times, &b.times)));
        assert_eq!(sum, s.map(|v| v * 50.0, GO).unwrap());
    }

    #[test]
    fn different_columns_are_errors_in_sums() {
        let series = |columns: &[&str]| sample(&mut 3, columns, 30);
        for (a, b, name) in [
            (series(&["a", "b"]), series(&["a"]), "b"),
            (series(&["a"]), series(&["a", "b"]), "b"),
            (series(&["a"]), series(&["c"]), "c"),
        ] {
            let mut g = Gather::new(Gathering::Sum(Missing::Skip));
            g.add(&a, GO).unwrap();
            let e = g.add(&b, GO).unwrap_err().to_string();
            let want = format!("some have `{name}` and others do not");
            assert!(e.contains(&want), "{e}");
        }
        assert!(
            Gather::new(Gathering::Sum(Missing::Gap))
                .finish(None, GO)
                .unwrap()
                .is_none()
        );
    }
}
